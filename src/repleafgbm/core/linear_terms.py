"""Straight-line steps taken before each tree (``linear_steps``).

A tree needs many splits to follow a straight effect. Before a tree is grown, the
column whose line lowers the loss most takes a small step, several times over; the
tree then only sees what the lines left. See docs/adr/0017-linear-steps.md.

A line is a table over the histogram bins of one raw numerical column, so it reads
nothing that a split could not read, and prediction is one table lookup per column.
"""

from __future__ import annotations

from bisect import bisect_left
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np

from repleafgbm.backends import make_split_backend
from repleafgbm.backends.base import BaseSplitBackend, _as_host
from repleafgbm.backends.numpy_backend import NumPySplitBackend
from repleafgbm.core.histogram import bin_features, compute_bin_thresholds
from repleafgbm.core.objectives import BaseObjective, Quantile

if TYPE_CHECKING:
    from repleafgbm.core.booster import BoosterParams
    from repleafgbm.data import RepLeafDataset

#: Share of the best line that one step takes. Not tied to the learning rate: a line
#: has one coefficient, so there is little to overfit. Studied at rates 0.05 and 0.025.
STEP_RATE = 0.1
#: A line must carry this share of all that its column explains; otherwise the
#: effect is bent or stepped, and the trees do it better.
MIN_STRAIGHT_SHARE = 0.85
#: After the first step of a round only this many candidates stay in the race.
MAX_LIVE = 32
#: Standardized values are cut here, so that no outlier decides a slope.
MAX_SCORE = 5.0
#: The straight-share test compares a line with this many groups of bins.
_GROUPS = 8


class LinearTerms:
    """The fitted lines of a model, in the order they were taken.

    Each term adds ``slope * (score[bin] - center)``. A feature has two scores per
    bin: its standardized mean value and the normal score of its rank. The last
    entry belongs to missing values and is zero, the score of an average row.
    """

    #: ``(n_rounds, n_terms)`` and the tables of the last ``predict``, for the next one.
    _summed: tuple[tuple[int, int], dict[int, np.ndarray]] | None = None

    def __init__(self) -> None:
        self.round: list[int] = []
        self.feature: list[int] = []
        self.kind: list[int] = []
        self.slope: list[float] = []
        self.center: list[float] = []
        #: Per used feature: bin thresholds, and scores of shape (2, n_bins + 1).
        self.thresholds: dict[int, np.ndarray] = {}
        self.scores: dict[int, np.ndarray] = {}

    @property
    def n_terms(self) -> int:
        return len(self.round)

    def add(self, round_: int, feature: int, kind: int, slope: float, center: float) -> None:
        self.round.append(round_)
        self.feature.append(feature)
        self.kind.append(kind)
        self.slope.append(slope)
        self.center.append(center)

    def tables(self, first: int, last: int) -> dict[int, np.ndarray]:
        """Per feature, the summed effect on each bin of the terms of rounds ``[first, last)``."""
        out: dict[int, np.ndarray] = {}
        for t in range(bisect_left(self.round, first), bisect_left(self.round, last)):
            f = self.feature[t]
            effect = self.slope[t] * (self.scores[f][self.kind[t]] - self.center[t])
            out[f] = out[f] + effect if f in out else effect
        return out

    def predict(self, X_raw: np.ndarray, n_rounds: int) -> np.ndarray:
        """Sum of all lines of the first ``n_rounds`` rounds for each row."""
        out = np.zeros(X_raw.shape[0], dtype=np.float64)
        key, summed = (n_rounds, self.n_terms), self._summed
        if summed is None or summed[0] != key:
            summed = self._summed = key, self.tables(0, n_rounds)
        for f, table in summed[1].items():
            out += table[bin_features(X_raw[:, [f]], [self.thresholds[f]])[:, 0]]
        return out

    def to_arrays(self) -> dict[str, np.ndarray]:
        arrays = {
            "round": np.asarray(self.round, dtype=np.int64),
            "feature": np.asarray(self.feature, dtype=np.int64),
            "kind": np.asarray(self.kind, dtype=np.int64),
            "slope": np.asarray(self.slope, dtype=np.float64),
            "center": np.asarray(self.center, dtype=np.float64),
        }
        for f, thresholds in self.thresholds.items():
            arrays[f"thresholds_{f}"] = thresholds
            arrays[f"scores_{f}"] = self.scores[f]
        return arrays

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> LinearTerms:
        terms = cls()
        for name in ("round", "feature", "kind", "slope", "center"):
            setattr(terms, name, arrays[name].tolist())
        for f in sorted(set(terms.feature)):
            terms.thresholds[f] = arrays[f"thresholds_{f}"]
            terms.scores[f] = arrays[f"scores_{f}"]
        return terms


class LinearSteps:
    """Takes the line steps of a fit. ``features`` are the numerical raw columns.

    ``backend`` adds up histograms, and with a recent Rust part it also runs the loop of
    ``step``. Both are the same bit for bit, so every backend gives the same lines.
    """

    def __init__(
        self,
        X_raw: np.ndarray,
        features: np.ndarray,
        n_steps: int,
        rate: float,
        l2: float,
        max_bins: int = 256,
        backend: BaseSplitBackend | None = None,
    ) -> None:
        self.features = np.asarray(features, dtype=np.int64)
        self.n_steps, self.rate, self.l2 = n_steps, rate, l2
        self._backend = backend or NumPySplitBackend()
        self._thresholds = compute_bin_thresholds(X_raw[:, self.features], max_bins=max_bins)
        #: Bins per feature, not counting the one of missing values.
        self._n_bins = [len(t) + 1 for t in self._thresholds]
        self._width = max(self._n_bins, default=0) + 1
        self._codes = self.codes(X_raw)
        #: The same bins, one line per row, as the kernels expect them. A view: the Rust
        #: kernel turns it back and so needs no copy either.
        self._binned = self._codes.T
        m = len(self.features)
        #: Scores of all candidates, (2 * m, width): values first, then ranks.
        self._scores = np.zeros((2 * m, self._width), dtype=np.float64)
        #: Group of every bin for the test of straightness; missing values have their own.
        self._groups = np.full((m, self._width), _GROUPS, dtype=np.int64)
        for j in range(m):
            count = np.bincount(self._codes[j], minlength=self._n_bins[j] + 1)[: self._n_bins[j]]
            middle = (np.cumsum(count) - count / 2) / max(count.sum(), 1)
            self._groups[j, : self._n_bins[j]] = np.minimum(_GROUPS * middle, _GROUPS - 1)
            value, rank = _bin_scores(X_raw[:, self.features[j]], self._codes[j], self._n_bins[j])
            self._scores[j, : len(value)] = value
            self._scores[m + j, : len(rank)] = rank

    def codes(self, X_raw: np.ndarray) -> np.ndarray:
        """Bin of every row, one line of the result per feature."""
        return np.ascontiguousarray(bin_features(X_raw[:, self.features], self._thresholds).T)

    def move(self, terms: LinearTerms, round_: int, codes: np.ndarray) -> np.ndarray:
        """What the steps of one round add to the scores of the rows behind ``codes``."""
        out = np.zeros(codes.shape[1], dtype=np.float64)
        for f, table in terms.tables(round_, round_ + 1).items():
            out += table[codes[np.searchsorted(self.features, f)]]
        return out

    def step(
        self, round_: int, grad: np.ndarray, hess: np.ndarray, rows: np.ndarray, terms: LinearTerms
    ) -> np.ndarray:
        """Take up to ``n_steps`` steps, record them, return the move of each training row.

        Slopes are fitted on ``rows``. A step counts only if the whole line also
        lowers the loss on the training rows outside ``rows``.
        """
        m, n = len(self.features), len(grad)
        inside = np.zeros(n, dtype=bool)
        inside[rows] = True
        h_sum = float(hess[rows].sum())
        if m == 0 or not h_sum > 0:
            return np.zeros(n, dtype=np.float64)
        g_sum = float(grad[rows].sum())
        used = hess > 0
        noise = float((grad[used] ** 2).sum() / hess[used].sum())
        native = getattr(self._backend, "_linear_steps", None)
        if native is not None:
            lines = native(
                self._codes, self._scores, self._groups, grad, hess, rows, inside, g_sum,
                h_sum, noise, self.l2, self.rate, self.n_steps, MAX_LIVE, MIN_STRAIGHT_SHARE,
                _GROUPS,
            )
            if lines is not None:
                for c, slope, center in lines:
                    # Keep NumPy scalar slopes in pickled LinearTerms too.
                    self._record(terms, round_, c, np.float64(slope), center)
                return self.move(terms, round_, self._codes)

        g_in, h_in = self._sums(rows, grad, hess)
        g_out, h_out = self._sums(np.flatnonzero(~inside), grad, hess)

        # Weighted mean and spread of every candidate, and its product with the gradient.
        S = self._scores
        g_twice, h_twice = np.tile(g_in, (2, 1)), np.tile(h_in, (2, 1))
        center = (h_twice * S).sum(1) / h_sum
        spread = (h_twice * S * S).sum(1) - center * center * h_sum
        product = (g_twice * S).sum(1) - g_sum * center
        alive = spread > 1e-6 * h_sum
        live = np.arange(2 * m)
        cross: dict[int, np.ndarray] = {}
        h_moved: np.ndarray | None = None  # what the steps so far added to the gradient

        first, taken = True, 0
        while taken < self.n_steps:
            size = np.where(alive[live], spread[live] + self.l2, 1.0)
            gain = np.where(alive[live], product[live] ** 2 / size, 0.0)
            if first and len(live) > MAX_LIVE:
                order = np.argsort(-gain, kind="stable")[:MAX_LIVE]
                live, gain = live[order], gain[order]
            first = False
            best = int(np.argmax(gain))
            if not gain[best] > 0:
                break
            c = int(live[best])
            j = c % m
            g_j, g_j_out = g_in[j], g_out[j]
            if h_moved is not None:
                sums = np.bincount(
                    self._codes[j] + self._width * inside.astype(np.intp),
                    weights=h_moved,
                    minlength=2 * self._width,
                )
                g_j_out, g_j = g_j_out + sums[: self._width], g_j + sums[self._width :]
            slope = -product[c] / (spread[c] + self.l2)
            effect = slope * (S[c] - center[c])
            change = float((g_j_out * effect + 0.5 * h_out[j] * effect * effect).sum())
            explained, n_groups = _explained(g_j, h_in[j], self._groups[j], g_sum, h_sum)
            beyond_luck = explained - (n_groups - 1) * noise
            straight = gain[best] - noise >= MIN_STRAIGHT_SHARE * beyond_luck
            if not straight or not change < 0:
                alive[c] = False
                continue
            taken += 1
            slope *= self.rate
            self._record(terms, round_, c, slope, float(center[c]))
            h_line = hess * (S[c] - center[c])[self._codes[j]]
            h_moved = slope * h_line if h_moved is None else h_moved + slope * h_line
            # The Hessian is held during a round, so the products move by known amounts.
            if c not in cross:
                weights = np.where(inside, h_line, 0.0)
                columns, column = np.unique(live % m, return_inverse=True)
                per_bin = np.stack(
                    [np.bincount(self._codes[q], weights, self._width) for q in columns]
                )
                cross[c] = (per_bin[column] * S[live]).sum(1)
            product[live] += slope * cross[c]
        return self.move(terms, round_, self._codes)

    def _record(
        self, terms: LinearTerms, round_: int, c: int, slope: float, center: float
    ) -> None:
        m = len(self.features)
        j = c % m
        f = int(self.features[j])
        if f not in terms.thresholds:
            terms.thresholds[f] = self._thresholds[j]
            terms.scores[f] = self._scores[[j, m + j], : self._n_bins[j] + 1].copy()
        terms.add(round_, f, c // m, slope, center)

    def _sums(
        self, rows: np.ndarray, grad: np.ndarray, hess: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gradient and Hessian sums per feature and bin over ``rows``."""
        hist = _as_host(self._backend.build_histograms(self._binned, rows, grad, hess, self._width))
        return hist[:, :, 0], hist[:, :, 1]


def _explained(
    g_bins: np.ndarray, h_bins: np.ndarray, group: np.ndarray, g_sum: float, h_sum: float
) -> tuple[float, int]:
    """Gain of cutting a column into groups of about equally many rows, and the groups in use."""
    g, h = (np.bincount(group, b, _GROUPS + 1) for b in (g_bins, h_bins))
    held = h > 1e-9
    return float((g[held] ** 2 / h[held]).sum() - g_sum * g_sum / h_sum), int(held.sum())


def _bin_scores(
    column: np.ndarray, codes: np.ndarray, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean standardized value and normal score of the rank for every bin; 0 for missing values."""
    counts = np.bincount(codes, minlength=n_bins + 1)[:n_bins].astype(np.float64)
    total = counts.sum()
    value, rank = np.zeros(n_bins + 1), np.zeros(n_bins + 1)
    if total == 0:
        return value, rank
    finite = np.isfinite(column)
    if finite.any():
        # Dividing first keeps the squares of huge values finite.
        scale = float(np.abs(column[finite]).max()) or 1.0
        x = column / scale
        mean, sd = float(x[finite].mean()), float(x[finite].std())
        if sd > 0:
            z = np.clip((x - mean) / sd, -1e6, 1e6)
            z[np.isnan(column)] = 0.0
            sums = np.bincount(codes, weights=z, minlength=n_bins + 1)[:n_bins]
            means = np.divide(sums, counts, out=np.zeros(n_bins), where=counts > 0)
            value[:n_bins] = np.clip(means, -MAX_SCORE, MAX_SCORE)
    share = np.clip((np.cumsum(counts) - counts / 2) / total, 0.5 / total, 1 - 0.5 / total)
    rank[:n_bins] = [NormalDist().inv_cdf(p) for p in share]
    return value, rank


def make_linear_steps(
    dataset: RepLeafDataset, params: BoosterParams, objective: BaseObjective
) -> LinearSteps | None:
    """The line steps of a single-output fit, or None when ``linear_steps`` is 0."""
    check_linear_steps(params.linear_steps)
    if params.linear_steps == 0:
        return None
    if isinstance(objective, Quantile):
        # Its Hessian of 1 is a convention, so neither the size of a step nor the check
        # on the rows left out says anything about the pinball loss.
        raise NotImplementedError(
            "linear_steps does not support the quantile loss; set linear_steps=0 or "
            "use another objective"
        )
    if not (params.subsample < 1.0 and params.subsample_freq > 0):
        raise ValueError(
            "linear_steps checks every line on the rows a round leaves out; "
            "set subsample below 1 and subsample_freq to at least 1"
        )
    X_raw = dataset.get_raw_features()
    categorical = set(dataset.metadata.routing_categorical_indices)
    return LinearSteps(
        X_raw,
        np.array([j for j in range(X_raw.shape[1]) if j not in categorical], dtype=np.int64),
        n_steps=int(params.linear_steps),
        rate=STEP_RATE,
        l2=params.l2_leaf,
        max_bins=params.max_bins,
        # An instance of its own: a backend caches the binned matrix it saw last.
        backend=make_split_backend("numpy" if params.split_backend == "numpy" else "auto"),
    )


def check_linear_steps(value: int, supported: bool = True) -> None:
    """Reject invalid values, and any use where lines are not implemented."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"linear_steps must be an integer >= 0, got {value!r}")
    if value and not supported:
        raise NotImplementedError(
            "linear_steps supports regression with one target and binary classification; "
            "set linear_steps=0 for more than two classes or several targets"
        )
