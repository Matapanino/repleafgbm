"""Losses and metrics for right-censored times.

A target is one signed number per row: the time for an event, minus the time for a
censored row (the convention of XGBoost and CatBoost). Rows censored at the time of
an event are still at risk then.
"""

from __future__ import annotations

import numpy as np

from repleafgbm.core.metrics import _METRIC_REGISTRY, BaseMetric
from repleafgbm.core.objectives import _OBJECTIVE_REGISTRY, BaseObjective


def encode_survival_target(event: np.ndarray, time: np.ndarray) -> np.ndarray:
    """One signed number per row: ``time`` where ``event`` is true, ``-time`` where censored.

    ``event`` is bool or 0/1. Safer than ``np.where(event, time, -time)``, which takes any
    number but 0 for an event and turns unsigned times into huge ones.
    """
    event, time = np.asarray(event), np.asarray(time, dtype=np.float64)
    if event.ndim != 1 or event.shape != time.shape:
        raise ValueError("event and time must be one-dimensional and of the same length")
    if not np.isin(event, (0, 1)).all():
        raise ValueError("event must hold only True/False or 1/0")
    if not np.isfinite(time).all():
        raise ValueError("time must be finite")
    if not (time > 0).all():
        raise ValueError(
            "time must be positive. Give rows with time 0 a small time below all others; "
            "only censored ones may be dropped"
        )
    return np.where(event.astype(bool), time, -time)


def checked_time(y: np.ndarray) -> np.ndarray:
    """The times of a signed target. An event at time 0 has no sign and would count as censored."""
    if not (np.isfinite(y) & (y != 0)).all():
        raise ValueError(
            "a survival target must be finite and non-zero: the time for an event, "
            "minus the time for a censored row"
        )
    return np.abs(y)


class _RiskSets:
    """Weighted risk sums at every event, with Efron's correction for ties.

    Kept in logarithms: after a row with a high score has left, the rows that remain are
    compared with each other only, however far below they are.
    """

    def __init__(self, y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None) -> None:
        w = np.ones(len(y)) if weight is None else weight
        time = checked_time(y)
        self.weight, self.event = w, (y > 0) & (w > 0)
        with np.errstate(divide="ignore"):
            self.log_risk = np.log(w) + raw
        self.times, self.group = np.unique(time, return_inverse=True)
        n = len(self.times)
        latest_first = np.argsort(-self.group, kind="stable")
        n_at_risk = np.cumsum(np.bincount(self.group, minlength=n)[::-1])[::-1]
        total = np.logaddexp.accumulate(self.log_risk[latest_first])[n_at_risk - 1]
        rows = np.flatnonzero(self.event)
        #: Time index of each event, and its place k among the d events tied with it.
        self.rows = rows = rows[np.argsort(self.group[rows], kind="stable")]
        self.event_group = g = self.group[rows]
        self.n_tied = np.bincount(g, minlength=n)
        first = np.cumsum(self.n_tied) - self.n_tied
        self.share = (np.arange(len(rows)) - first[g]) / self.n_tied[g]
        tied = np.minimum(self.log_sums(self.log_risk[rows])[g] - total[g], 0.0)
        self.log_denominator = total[g] + np.log1p(-self.share * np.exp(tied))
        self.event_weight = (np.bincount(g, w[rows], n) / np.maximum(self.n_tied, 1))[g]

    def log_sums(self, values: np.ndarray) -> np.ndarray:
        """Per time, the logarithm of the sum of ``exp(values)`` over its tied events."""
        top = np.full(len(self.times), -np.inf)
        np.maximum.at(top, self.event_group, values)
        sums = np.bincount(
            self.event_group, np.exp(values - top[self.event_group]), len(self.times)
        )
        with np.errstate(divide="ignore"):
            return top + np.log(sums)

    def expected_events(self) -> np.ndarray:
        """Per row, its cumulative hazard up to its own time, times its weight.

        Of the k-th of d events tied with it, an event row collects only 1 - k/d.
        """
        hazard = np.log(self.event_weight) - self.log_denominator
        upto = np.logaddexp.accumulate(self.log_sums(hazard))
        out = upto[self.group]
        own = self.log_sums(hazard + np.log1p(-self.share))
        before = np.r_[-np.inf, upto[:-1]]
        out[self.rows] = np.logaddexp(before, own)[self.event_group]
        return np.exp(self.log_risk + out)


class CoxPH(BaseObjective):
    """Negative log partial likelihood of the Cox model, Efron's method for ties.

    The raw score is the log relative risk; higher means earlier events. Rows are
    coupled through the risk sets, so case weights enter there as well and the
    gradient cannot be computed row by row. The Hessian is the expected number of events of
    a row: the curvature of an upper bound of the loss that is a sum over rows, so that a leaf
    (``ConstantLeafModel.log_steps``) never raises the loss.
    """

    name = "cox"
    censored = True

    def init_score(self, y: np.ndarray, weight: np.ndarray | None = None) -> float:
        checked_time(y)
        if not ((y > 0) if weight is None else (y > 0) & (weight > 0)).any():
            raise ValueError("objective='cox' needs at least one event with positive weight")
        return 0.0

    def grad_hess(self, y: np.ndarray, raw_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.weighted_grad_hess(y, raw_pred, None)

    def weighted_grad_hess(
        self, y: np.ndarray, raw_pred: np.ndarray, weight: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        s = _RiskSets(y, raw_pred, weight)
        expected = s.expected_events()
        # Of a row that hardly is at risk, so that a leaf of such rows never divides by zero.
        least = 1e-12 * np.where(s.weight > 0, s.weight, s.weight[s.weight > 0].min())
        return expected - s.weight * s.event, np.maximum(expected, least)

    def transform(self, raw_pred: np.ndarray) -> np.ndarray:
        return raw_pred


def cox_deviance(y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Negative log partial likelihood per (weighted) event."""
    if not np.isfinite(raw).all():
        raise ValueError("scores must be finite")
    s = _RiskSets(y, raw, weight)
    if not len(s.rows):
        raise ValueError("the partial likelihood needs at least one event")
    w = s.weight[s.rows]
    return float((s.event_weight @ s.log_denominator - w @ raw[s.rows]) / w.sum())


def log_baseline_hazard(
    y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Event times and the log cumulative hazard of a row with score 0 at those times.

    Breslow's estimate, with the treatment of ties that the loss has (Efron).
    """
    s = _RiskSets(y, raw, weight)
    jumps = s.log_sums(np.log(s.event_weight) - s.log_denominator)
    held = s.n_tied > 0
    return s.times[held], np.logaddexp.accumulate(jumps[held])


def concordance_index(
    y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None
) -> float:
    """Harrell's C: share of comparable pairs in which the earlier event scores higher.

    A pair counts if the earlier time is an event; an event and a censored row at the
    same time are comparable, two events at the same time are not. Equal scores count
    half. ``weight`` weights a pair by the product of its two rows. O(n log n).

    ``y`` holds signed times. Of a model that predicts times, pass minus its predictions.
    """
    y, score = np.asarray(y, dtype=np.float64), np.asarray(score, dtype=np.float64)
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=np.float64)
    if not len(y) == len(score) == len(w):
        raise ValueError("the target, the scores and the weights must have the same length")
    time, event = checked_time(y), y > 0
    # Later rows first; at one time the censored rows come before the events.
    order = np.lexsort((event, -time))
    _, rank = np.unique(score, return_inverse=True)
    block = np.cumsum(np.r_[True, (np.diff(time[order]) != 0) | (np.diff(event[order]) != 0)])
    below, equal, total = _earlier_weight(rank[order], block, w[order])
    e = event[order]
    we = w[order][e]
    pairs = float(we @ total[e])
    if not pairs > 0:
        raise ValueError(
            "the concordance index needs at least one comparable pair of rows. "
            "For early stopping only, try eval_metric='cox_deviance' if there is an event"
        )
    return float(we @ (below[e] + 0.5 * equal[e]) / pairs)


def _earlier_weight(
    rank: np.ndarray, block: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row, the weight of all rows in earlier blocks: of lower rank, of equal rank, in all.

    Rows are kept sorted by rank and split by the binary digits of ``block``, highest
    digit first. Two rows of different blocks part at exactly one digit, where the row of
    the earlier block goes left; that is where the pair is counted.
    """
    n = len(rank)
    below, equal = np.zeros(n), np.zeros(n)
    row = np.argsort(rank, kind="stable")
    index = np.arange(n)
    for digit in range(int(block.max()).bit_length() - 1, -1, -1):
        b, r = block[row], rank[row]
        right = (b >> digit) & 1 == 1
        part = b >> (digit + 1)
        part_first, part_end = _runs(part[1:] != part[:-1])
        tie_first, tie_end = _runs((part[1:] != part[:-1]) | (r[1:] != r[:-1]))
        left_weight = np.r_[0.0, np.cumsum(np.where(right, 0.0, weight[row]))]
        below[row[right]] += (left_weight[tie_first] - left_weight[part_first])[right]
        equal[row[right]] += (left_weight[tie_end] - left_weight[tie_first])[right]
        # Stable partition of every part into its left and right rows.
        n_left = np.r_[0, np.cumsum(~right)]
        left_before = n_left[:-1] - n_left[part_first]
        to = np.where(
            right, index - left_before + n_left[part_end] - n_left[part_first],
            part_first + left_before,
        )
        row_next = np.empty_like(row)
        row_next[to] = row
        row = row_next
    per_block = np.bincount(block, weight)
    return below, equal, (np.cumsum(per_block) - per_block)[block]


def _runs(changes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First index and end index of the run each element belongs to."""
    starts = np.flatnonzero(np.r_[True, changes])
    run = np.cumsum(np.r_[True, changes]) - 1
    return starts[run], np.r_[starts[1:], len(changes) + 1][run]


class CoxDeviance(BaseMetric):
    """Cox's partial likelihood loss per event, with risk sets among the scored rows only."""

    name = "cox_deviance"
    minimize = True
    censored = weighted = True

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray | None = None
    ) -> float:
        return cox_deviance(y_true, y_pred, weight)


class Concordance(BaseMetric):
    """Harrell's concordance index. It sees the order of the rows only, not over-confidence."""

    name = "concordance"
    minimize = False
    censored = weighted = True

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray | None = None
    ) -> float:
        return concordance_index(y_true, y_pred, weight)


_OBJECTIVE_REGISTRY[CoxPH.name] = CoxPH
_METRIC_REGISTRY.update({m.name: m for m in (CoxDeviance, Concordance)})
