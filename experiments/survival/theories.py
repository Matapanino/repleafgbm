"""Second set of candidates: laws from theory and formulas that exist already, as losses and leaves for boosting."""
from __future__ import annotations

import numpy as np
from candidates import CoxMM, LogLeaf, TwoHeads
from scipy.special import log_ndtr
from scoring import kaplan_meier

from repleafgbm.core.leaf_models import BaseLeafModel, ConstantLeafModel, LeafValues


class OwnLaw(TwoHeads):
    """Every row bends the common hazard by a law of its own: hazard(t|x) = h0(t) exp(F(x) + G(x) a(t)).

    With ``clock="log"`` a(t) is log t, so a row's hazard differs from the common one by a Weibull factor (level and shape);
    with ``clock="time"`` it is t, a Gompertz factor (level and rate of ageing). a(t) is centred and has the standard
    deviation ``s`` over the event times, constant in blocks. This is the limit of a penalty on what breaks the law."""

    def __init__(self, s: float = 0.5, blocks: int = 16, clock: str = "log") -> None:
        super().__init__(s, blocks)
        self.clock, self.values = clock, None

    def init_score(self, y, weight=None):
        self.values = None
        start = super().init_score(y, weight)
        times, _, d, block, _ = super().prepare(y)
        u = np.log(times) if self.clock == "log" else times
        weight = np.bincount(block, d, self.blocks)
        mean = np.divide(np.bincount(block, d * u, self.blocks), weight, out=np.full(self.blocks, np.nan), where=weight > 0)
        filled = np.flatnonzero(weight)
        mean = mean[filled[np.maximum(np.searchsorted(filled, np.arange(self.blocks), side="right") - 1, 0)]]  # empty block: as before it
        centre = np.average(mean, weights=weight)
        spread = np.sqrt(np.average((mean - centre) ** 2, weights=weight))
        self.values = np.clip(self.s * (mean - centre) / max(spread, 1e-12), -3 * self.s, 3 * self.s)
        return start

    def prepare(self, y):
        times, group, d, block, a = super().prepare(y)
        return times, group, d, block, a if self.values is None else self.values


class FirstHitting:
    """Health starts at exp(F), drifts by G - 1 per unit of time and trembles; the event is the first time it reaches zero.

    No law for the time itself is assumed: time runs on a clock on which the mean curve of the training rows is Kaplan-Meier's.
    The clock is set again every ``every`` rounds, as Cox's baseline is with every score. Effects of the start fade, effects of
    the drift stay, and G > 1 leaves rows that never have the event."""

    name, integer_labels, n_classes = "hitting", False, 2

    def __init__(self, every: int = 10) -> None:
        self.every, self.calls, self.history = every, 0, []

    def init_score(self, y, weight=None):
        self.times = np.unique(np.abs(y[y > 0]))
        after, before = kaplan_meier(y, self.times), kaplan_meier(y, self.times, left=True)
        self.after = -np.log(np.maximum(after, 0.25 / len(y)))  # hazard of the whole table after an event time ...
        self.middle = -np.log(0.5 * (after + before))  # ... and in the middle of its step, where the event itself sits
        self.grid = np.unique(np.quantile(np.r_[self.middle, self.after], np.linspace(0, 1, 40)))
        self.set_clock(np.zeros((1, 2)))
        return np.zeros(2)

    def set_clock(self, raw):
        some = raw[::-(-len(raw) // 1000)]
        low, high = np.full(len(self.grid), np.log(1e-4)), np.full(len(self.grid), np.log(1e4))
        for _ in range(45):
            mid = 0.5 * (low + high)
            more = np.exp(self.log_survival(np.exp(mid)[None, :], some[:, :1], some[:, 1:])).mean(0) > np.exp(-self.grid)
            low, high = np.where(more, mid, low), np.where(more, high, mid)
        self.clock = np.maximum.accumulate(0.5 * (low + high))

    def _on_clock(self, hazard):
        return np.exp(np.interp(np.log(hazard), np.log(self.grid), self.clock))

    def tau(self, t):
        """Time of an observed row. Before the first training event nothing is known of the clock: it stands at that event."""
        return self._on_clock(np.interp(t, self.times, self.middle))

    @staticmethod
    def _parts(tau, f, g):
        start, drift, root = np.exp(np.clip(f, -8, 8)), g - 1.0, np.sqrt(tau)
        up = log_ndtr((start + drift * tau) / root)
        down = -2 * start * drift + log_ndtr((drift * tau - start) / root)
        return start, drift, root, up, down, up + np.log(-np.expm1(np.minimum(down - up, -1e-13)))

    def log_survival(self, tau, f, g):
        return self._parts(tau, f, g)[-1]

    def slopes(self, tau, event, f, g):
        """Derivatives of the negative log likelihood."""
        start, drift, root, _, down, alive = self._parts(tau, f, g)
        z = start + drift * tau
        density = np.exp(-0.5 * z * z / tau - 0.5 * np.log(2 * np.pi) - alive)
        never = np.exp(np.minimum(down - alive, 300))
        return (np.where(event, start * z / tau - 1, -start * (2 * density / root + 2 * drift * never)), np.where(event, z, -2 * start * never))

    def grad_hess(self, y, raw):
        if self.calls % self.every == 0 and self.calls:
            self.set_clock(raw)
        self.calls += 1
        self.history.append(self.clock)
        return self.derivatives(y, raw)

    def derivatives(self, y, raw):
        tau, event, (f, g), e = self.tau(np.abs(y)), y > 0, raw.T, 1e-4
        first = np.column_stack(self.slopes(tau, event, f, g))
        second = np.column_stack([self.slopes(tau, event, f + e, g)[0] - self.slopes(tau, event, f - e, g)[0],
                                  self.slopes(tau, event, f, g + e)[1] - self.slopes(tau, event, f, g - e)[1]]) / (2 * e)
        return first, np.maximum(second, np.maximum(0.2 * np.abs(first), 1e-6))  # the loss is not convex everywhere

    def loss(self, y, raw):
        tau, event, (f, g) = self.tau(np.abs(y)), y > 0, raw.T
        start = np.exp(np.clip(f, -8, 8))
        dead = -np.clip(f, -8, 8) + (start + (g - 1) * tau) ** 2 / (2 * tau) + 1.5 * np.log(tau)
        return float(np.where(event, dead, -self.log_survival(tau, f, g)).sum())

    def curves(self, raw, times):
        seen = np.searchsorted(self.times, times, side="right")
        out = np.ones((len(raw), len(times)))
        out[:, seen > 0] = np.exp(self.log_survival(self._on_clock(self.after[seen[seen > 0] - 1])[None, :], raw[:, :1], raw[:, 1:]))
        return out

    def transform(self, raw):
        return raw


class Pull(CoxMM):
    """Cox plus imaginary events that happen as an existing formula expects: g = (1 + eta) E - O - eta E_formula.

    ``count`` is their number, so that the formula counts less the more real events there are. With exact leaf values a leaf
    becomes log((O + eta E_formula + c) / ((1 + eta) E + c)). ``known`` maps the number of rows to the formula's scores."""

    def __init__(self, count: float, known: dict[int, np.ndarray]) -> None:
        super().__init__()
        self.count, self.known, self.target = count, known, {}

    def weighted_grad_hess(self, y, raw_pred, weight):
        n = len(y)
        if n not in self.target:
            self.target[n] = super().weighted_grad_hess(y, self.known[n], weight)[1]
        eta = self.count / (y > 0).sum()
        g, h = super().weighted_grad_hess(y, raw_pred, weight)
        return g + eta * (h - self.target[n]), (1 + eta) * h


class SlopeLeaf(BaseLeafModel):
    """A leaf corrects the level and the slope of one column of the representation, the starting score (its last column).

    For gradients E - O with the Hessian E. ``l2_slope`` counts events times the squared unit of that column."""

    name, uses_embeddings = "slope", True

    def __init__(self, l2: float = 1.0, l2_slope: float = 2.0) -> None:
        self.l2, self.l2_slope = l2, l2_slope

    def fit_leaves(self, leaf_rows, grad, hess, Z=None):
        k, d = len(leaf_rows), Z.shape[1]
        out = LeafValues(bias=np.zeros(k), weights=np.zeros((k, d)), z_min=np.zeros((k, d)), z_max=np.zeros((k, d)))
        for i, rows in enumerate(leaf_rows):
            g, h, s = grad[rows], hess[rows], Z[rows, -1].astype(np.float64)
            centre = (h @ s) / max(h.sum(), 1e-12)
            level = np.log1p(max(-g.sum() / (h.sum() + self.l2), -1 + 1e-6))  # exact, as in LogLeaf
            slope = -(g @ (s - centre)) / (h @ (s - centre) ** 2 + self.l2_slope)
            out.bias[i], out.weights[i, -1] = level - slope * centre, slope
            out.z_min[i], out.z_max[i] = Z[rows].min(0), Z[rows].max(0)
        return out


class TimedChance:
    """Weighted log loss of "has had the event by time z" for rows repeated at several z, starting from known chances."""

    def __init__(self) -> None:
        self.known = {}  # by number of rows: weights, starting score

    def init_score(self, y, weight=None):
        return 0.0

    def grad_hess(self, y, raw):
        w, start = self.known[len(y)]
        p = 0.5 * (1 + np.tanh(0.5 * (raw + start)))
        return w * (p - y), np.maximum(w * p * (1 - p), 1e-12)

    def weighted_grad_hess(self, y, raw, weight):
        return self.grad_hess(y, raw)

    def loss(self, y, raw):
        w, start = self.known[len(y)]
        f = raw + start
        return float((w * (np.logaddexp(0.0, f) - y * f)).sum() / w.sum())

    def transform(self, raw):
        return raw


class OneHead(LogLeaf):
    """Of a round's trees, one per score, only the one with the largest gain is kept (non-cyclic boosting, Thomas et al. 2018).

    Without this a second score that has nothing to learn picks up noise in every round and stops the training of the first
    one early. ``scale`` holds the ridge of every score relative to ``l2``, because scores have different units."""

    def __init__(self, l2, columns=(0,), scale=(1.0, 1.0)):
        super().__init__(l2=l2)
        self.columns, self.scale, self.kept = columns, scale, []

    def fit_leaves_multiclass(self, leaf_rows_per_class, grad, hess, Z):
        out, gain = [], []
        for k, rows in enumerate(leaf_rows_per_class):
            l2 = self.l2 * self.scale[k]
            out.append((LogLeaf if k in self.columns else ConstantLeafModel)(l2=l2).fit_leaves(rows, grad[:, k], hess[:, k], Z))
            gain.append(sum(grad[r, k].sum() ** 2 / (hess[r, k].sum() + l2) for r in rows))
        self.kept.append(int(np.argmax(gain)))
        return [fit if k == self.kept[-1] else LeafValues(bias=np.zeros_like(fit.bias), weights=fit.weights) for k, fit in enumerate(out)]


def seen_by(y, ytr, times):
    """Rows repeated at every time whose state is known: row, time index, state, and inverse chance of being seen."""
    t, e = np.abs(y), y > 0
    g_row = np.maximum(kaplan_meier(ytr, t, censoring=True, left=True), 0.05)
    g_at = np.maximum(kaplan_meier(ytr, times, censoring=True), 0.05)
    done, alive = (t[:, None] <= times[None, :]) & e[:, None], t[:, None] > times[None, :]
    i, k = np.nonzero(done | alive)
    state = done[i, k]
    return i, k, state.astype(float), np.where(state, 1 / g_row[i], 1 / g_at[k])


def widths(times):
    """Share of every time in the integral over time (trapezoids), as in the integrated Brier score; mean 1."""
    if len(times) < 2:
        return np.ones(len(times))
    w = np.r_[0.0, np.diff(times)] + np.r_[np.diff(times), 0.0]
    return w / w.mean()
