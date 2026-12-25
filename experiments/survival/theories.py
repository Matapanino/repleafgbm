"""Second set of candidates: laws from theory and formulas that exist already, as losses and leaves for boosting."""
from __future__ import annotations

import numpy as np
from candidates import CoxMM, TwoHeads
from scipy.special import log_ndtr
from scoring import kaplan_meier

from repleafgbm.core.leaf_models import BaseLeafModel, LeafValues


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

    Time runs on a clock on which the whole table follows the case F = G = 0 exactly, so that no law for the time itself is
    assumed. Effects of the start fade, effects of the drift stay, and G > 1 leaves rows that never have the event."""

    name, integer_labels, n_classes = "hitting", False, 2

    def init_score(self, y, weight=None):
        t = np.unique(np.abs(y[y > 0]))
        s = 0.5 * (kaplan_meier(y, t) + kaplan_meier(y, t, left=True))  # an event sits in the middle of its step
        low, high = np.full(len(t), np.log(1e-4)), np.full(len(t), np.log(1e3))
        for _ in range(60):
            mid = 0.5 * (low + high)
            more = np.exp(self.log_survival(np.exp(mid), 0.0, 0.0)) > s
            low, high = np.where(more, mid, low), np.where(more, high, mid)
        self.knots, self.clock = np.r_[0.0, t], np.r_[0.0, np.maximum.accumulate(np.exp(0.5 * (low + high)))]
        return np.zeros(2)

    def tau(self, t):
        return np.maximum(np.interp(t, self.knots, self.clock), 1e-6)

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
        return np.exp(self.log_survival(self.tau(times)[None, :], raw[:, :1], raw[:, 1:]))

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
    """A leaf corrects the level and the slope of one column of the representation, the starting score (its last column)."""

    name, uses_embeddings = "slope", True

    def __init__(self, l2: float = 1.0, l2_slope: float = 10.0) -> None:
        self.l2, self.l2_slope = l2, l2_slope

    def fit_leaves(self, leaf_rows, grad, hess, Z=None):
        k, d = len(leaf_rows), Z.shape[1]
        out = LeafValues(bias=np.zeros(k), weights=np.zeros((k, d)), z_min=np.zeros((k, d)), z_max=np.zeros((k, d)))
        for i, rows in enumerate(leaf_rows):
            g, h, s = grad[rows], hess[rows], Z[rows, -1].astype(np.float64)
            centre = (h @ s) / max(h.sum(), 1e-12)
            level = -g.sum() / (h.sum() + self.l2)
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


def seen_by(y, ytr, times):
    """Rows repeated at every time whose state is known: row, time index, state, and inverse chance of being seen."""
    t, e = np.abs(y), y > 0
    g_row = np.maximum(kaplan_meier(ytr, t, censoring=True, left=True), 0.05)
    g_at = np.maximum(kaplan_meier(ytr, times, censoring=True), 0.05)
    done, alive = (t[:, None] <= times[None, :]) & e[:, None], t[:, None] > times[None, :]
    i, k = np.nonzero(done | alive)
    state = done[i, k]
    return i, k, state.astype(float), np.where(state, 1 / g_row[i], 1 / g_at[k])
