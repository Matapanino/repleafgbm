"""Losses and metrics for right-censored times.

A target is one signed number per row: the time for an event, minus the time for a
censored row (the convention of XGBoost and CatBoost). Rows censored at the time of
an event are still at risk then.
"""

from __future__ import annotations

import numpy as np

from repleafgbm.core.metrics import _METRIC_REGISTRY, BaseMetric
from repleafgbm.core.objectives import _OBJECTIVE_REGISTRY, BaseObjective

#: Scores this far below the largest one count as equally small, which keeps
#: the inverse squares of the risk sums within the range of floats.
_MAX_SPREAD = 300.0


def encode_survival_target(event: np.ndarray, time: np.ndarray) -> np.ndarray:
    """``time`` where ``event`` is true, ``-time`` where the row is censored."""
    event, time = np.asarray(event), np.asarray(time, dtype=np.float64)
    if event.ndim != 1 or event.shape != time.shape:
        raise ValueError("event and time must be one-dimensional and of the same length")
    if not np.isin(event, (0, 1)).all():
        raise ValueError("event must hold only True/False or 1/0")
    if not np.isfinite(time).all():
        raise ValueError("time must be finite")
    if not (time > 0).all():
        raise ValueError("time must be positive; shift or drop rows with time 0")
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
    """Weighted risk sums at every event, with Efron's correction for ties."""

    def __init__(self, y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None) -> None:
        w = np.ones(len(y)) if weight is None else weight
        time = checked_time(y)
        self.event = (y > 0) & (w > 0)
        #: Relative risks; the partial likelihood does not see the shift.
        self.shift = float(raw.max())
        self.risk = np.exp(np.maximum(raw - self.shift, -_MAX_SPREAD))
        at_risk = w * self.risk
        self.times, group = np.unique(time, return_inverse=True)
        n = len(self.times)
        by_time = np.bincount(group, at_risk, n)
        total = np.cumsum(by_time[::-1])[::-1]
        rows = np.flatnonzero(self.event)
        #: Time index of each event, and its place k among the d events tied with it.
        rows = rows[np.argsort(group[rows], kind="stable")]
        g = group[rows]
        self.n_tied = np.bincount(g, minlength=n)
        first = np.cumsum(self.n_tied) - self.n_tied
        self.share = (np.arange(len(rows)) - first[g]) / self.n_tied[g]
        tied = np.bincount(g, at_risk[rows], n)
        self.denominator = total[g] - self.share * tied[g]
        self.event_weight = (np.bincount(g, w[rows], n) / np.maximum(self.n_tied, 1))[g]
        self.group, self.event_group, self.rows, self.weight = group, g, rows, w

    def sums(self, values: np.ndarray) -> np.ndarray:
        """Per time, the sum over its tied events."""
        return np.bincount(self.event_group, values, len(self.times))


class CoxPH(BaseObjective):
    """Negative log partial likelihood of the Cox model, Efron's method for ties.

    The raw score is the log relative risk; higher means earlier events. Rows are
    coupled through the risk sets, so case weights enter there as well and the
    gradient cannot be computed row by row. The Hessian is the diagonal.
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
        per_event = s.event_weight / s.denominator
        per_event2 = per_event / s.denominator
        # Everybody at risk collects the terms of all event times up to the own time;
        # a tied event leaves the k-th term of its own time with only 1 - k/d.
        hazard = np.cumsum(s.sums(per_event))[s.group]
        square = np.cumsum(s.sums(per_event2))[s.group]
        own, keep = s.event_group, 1.0 - s.share
        hazard[s.rows] -= s.sums(per_event * s.share)[own]
        square[s.rows] -= s.sums(per_event2 * (1.0 - keep**2))[own]
        at_risk = s.weight * s.risk
        grad = at_risk * hazard - s.weight * s.event
        hess = at_risk * hazard - at_risk**2 * square
        return grad, np.maximum(hess, 1e-12)

    def transform(self, raw_pred: np.ndarray) -> np.ndarray:
        return raw_pred


def cox_deviance(y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Negative log partial likelihood per (weighted) event."""
    if not np.isfinite(raw).all():
        raise ValueError("scores must be finite")
    s = _RiskSets(y, raw, weight)
    if not len(s.rows):
        raise ValueError("the partial likelihood needs at least one event")
    # In logarithms throughout, so that scores may be any distance apart.
    with np.errstate(divide="ignore"):
        at_risk = np.log(s.weight) + raw
    latest_first = np.argsort(-s.group, kind="stable")
    n_at_risk = np.cumsum(np.bincount(s.group)[::-1])[::-1]
    total = np.logaddexp.accumulate(at_risk[latest_first])[n_at_risk - 1]
    top = np.full(len(s.times), -np.inf)
    np.maximum.at(top, s.event_group, at_risk[s.rows])
    g = s.event_group
    tied = top[g] + np.log(s.sums(np.exp(at_risk[s.rows] - top[g]))[g])
    denominator = total[g] + np.log1p(-s.share * np.exp(np.minimum(tied - total[g], 0.0)))
    w = s.weight[s.rows]
    return float((s.event_weight @ denominator - w @ raw[s.rows]) / w.sum())


def baseline_hazard(
    y: np.ndarray, raw: np.ndarray, weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Event times and the cumulative hazard of a row with score 0 at those times."""
    s = _RiskSets(y, raw, weight)
    jumps = s.sums(s.event_weight / s.denominator)
    held = s.n_tied > 0
    return s.times[held], np.cumsum(jumps[held]) * np.exp(-s.shift)


def concordance_index(
    y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None
) -> float:
    """Harrell's C: share of comparable pairs in which the earlier event scores higher.

    A pair counts if the earlier time is an event; an event and a censored row at the
    same time are comparable, two events at the same time are not. Equal scores count
    half. ``weight`` weights a pair by the product of its two rows. O(n log n).
    """
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=np.float64)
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
        raise ValueError("the concordance index needs at least one comparable pair")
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

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return cox_deviance(y_true, y_pred)


class Concordance(BaseMetric):
    """Harrell's concordance index. It sees the order of the rows only, not over-confidence."""

    name = "concordance"
    minimize = False

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return concordance_index(y_true, y_pred)


_OBJECTIVE_REGISTRY[CoxPH.name] = CoxPH
_METRIC_REGISTRY.update({m.name: m for m in (CoxDeviance, Concordance)})
