"""Candidate losses and leaves for right-censored data; the winners move into the library.

Targets are signed times (minus for censored rows). Notation: E_i = risk * cumulative hazard is the
expected number of events of row i, O_i its event flag, so the Cox gradient is E - O.
"""
from __future__ import annotations

import numpy as np

from repleafgbm.core.leaf_models import ConstantLeafModel, LeafValues
from repleafgbm.core.objectives import BaseObjective
from repleafgbm.core.survival import CoxPH, _RiskSets, cox_deviance


class Stateful(BaseObjective):
    """A loss with a number of its own (theta, sigma): the estimator copies objectives, but the metric has to see that number."""

    def __deepcopy__(self, memo):
        return self


class CoxMM(Stateful):
    """Cox with the Hessian E, the curvature of a separable upper bound of the loss.

    ``power`` weights an event by (share of rows still at risk) ** power: 0 is Cox, 1 is close to
    what Harrell's C rewards. ``diagonal`` restores the true diagonal, as XGBoost uses it."""

    name = "cox"

    def __init__(self, power: float = 0.0, diagonal: bool = False) -> None:
        assert not (power and diagonal)
        self.power, self.diagonal = power, diagonal

    def init_score(self, y, weight=None):
        return 0.0

    def grad_hess(self, y, raw_pred):
        return self.weighted_grad_hess(y, raw_pred, None)

    def weighted_grad_hess(self, y, raw_pred, weight):
        if self.diagonal:
            return CoxPH().weighted_grad_hess(y, raw_pred, weight)
        s = _RiskSets(y, raw_pred, weight)
        at = np.cumsum(np.bincount(s.group, s.weight, len(s.times))[::-1])[::-1] / s.weight.sum()
        omega = at[s.event_group] ** self.power
        per_event = np.log(omega * s.event_weight) - s.log_denominator
        observed = np.zeros(len(y))
        observed[s.rows] = omega
        expected = np.exp(s.log_risk + s.log_collected(per_event))
        # Rows censored before the first event have no gradient and no Hessian; a zero would turn a linear leaf's check into 0/0.
        return expected - s.weight * observed, np.maximum(expected, 1e-12)

    def transform(self, raw_pred):
        return raw_pred


class LogLeaf(ConstantLeafModel):
    """Exact minimiser of the upper bound in a leaf, with ``l2`` as a count of prior events: log((O + c) / (E + c)).

    Only for gradients E - O with the Hessian E. With several scores per row, ``columns`` names those of this kind."""

    columns = (0,)

    def fit_leaves_multiclass(self, leaf_rows_per_class, grad, hess, Z):
        plain = ConstantLeafModel(l2=self.l2)
        return [(self if k in self.columns else plain).fit_leaves(rows, grad[:, k], hess[:, k], Z) for k, rows in enumerate(leaf_rows_per_class)]

    def fit_leaves(self, leaf_rows, grad, hess, Z=None):
        fit = super().fit_leaves(leaf_rows, grad, hess, Z)
        return LeafValues(bias=np.log1p(np.maximum(fit.bias, -1 + 1e-6)), weights=fit.weights)


class AFT(Stateful):
    """log T = F + sigma * noise. Gradient and Hessian are multiplied by sigma^2, so that ridge keeps its meaning.

    ``sigma=None`` re-estimates it from the present scores in every round."""

    name = "aft"

    def __init__(self, noise: str = "normal", sigma: float | None = None) -> None:
        self.noise, self.sigma, self.last = noise, sigma, sigma

    def init_score(self, y, weight=None):
        t = np.log(np.abs(y))
        f, s = float(t.mean()), None
        for _ in range(50):
            raw = np.full(len(y), f)
            s = self.scale(y, raw)
            g, h = self._grad_hess(y, raw, s)
            step = float(np.clip(-g.sum() / h.sum(), -5 * s, 5 * s))
            f += step
            if abs(step) < 1e-9 * (1 + abs(f)):
                break
        return f

    def parts(self, z, event):
        """Negative log density (events) or log survival (censored) in units of sigma: value, first, second derivative."""
        if self.noise == "normal":
            from scipy.special import log_ndtr

            log_s = log_ndtr(-z)
            hazard = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - log_s)
            return (np.where(event, 0.5 * z * z + 0.5 * np.log(2 * np.pi), -log_s), np.where(event, z, hazard),
                    np.where(event, 1.0, np.clip(hazard * (hazard - z), 1e-12, 1.0)))
        if self.noise == "logistic":
            p = 0.5 * (1 + np.tanh(0.5 * z))
            soft = np.logaddexp(0.0, z)
            return np.where(event, 2 * soft - z, soft), np.where(event, 2 * p - 1, p), np.where(event, 2.0, 1.0) * np.maximum(p * (1 - p), 1e-12)
        e = np.exp(np.minimum(z, 30.0))  # extreme value: Weibull times
        return np.where(event, e - z, e), np.where(event, e - 1, e), np.maximum(e, 1e-12)

    def loss(self, y, raw, sigma):
        event = y > 0
        value, *_ = self.parts((np.log(np.abs(y)) - raw) / sigma, event)
        return float((value + event * np.log(sigma)).sum())

    def scale(self, y, raw):
        """Maximum likelihood of 1/sigma given the scores: a convex problem in one number, by Newton with bounds."""
        if self.sigma is not None:
            return self.sigma
        r, event = np.log(np.abs(y)) - raw, y > 0
        tau = 1.0 / max(float(np.sqrt(np.mean(r * r))), 1e-3)
        low, high = 0.0, np.inf
        for _ in range(60):
            _, first, second = self.parts(tau * r, event)
            slope, curve = float((first * r).sum() - event.sum() / tau), float((second * r * r).sum() + event.sum() / tau**2)
            low, high = (tau, high) if slope < 0 else (low, tau)
            new = tau - slope / curve
            new = new if low < new < high else (0.5 * (low + high) if np.isfinite(high) else 2 * tau)
            if abs(new - tau) < 1e-10 * tau:
                break
            tau = min(new, 1e4)
        return 1.0 / tau

    def _grad_hess(self, y, raw, sigma):
        _, first, second = self.parts((np.log(np.abs(y)) - raw) / sigma, y > 0)
        return -sigma * first, second

    def grad_hess(self, y, raw_pred):
        self.last = self.scale(y, raw_pred)
        return self._grad_hess(y, raw_pred, self.last)

    def curves(self, raw, sigma, times):
        z = (np.log(times)[None, :] - raw[:, None]) / sigma
        return np.exp(-self.parts(z, np.zeros(z.shape, bool))[0])

    def transform(self, raw_pred):
        return raw_pred


class TwoHeads:
    """Cox with an effect that changes over time: hazard(t|x) = h0(t) exp(F(x) + a(t) G(x)).

    ``a`` runs from -sqrt(3) s to +sqrt(3) s over the event times, constant in blocks; s=0 is Cox.
    Raw scores have the columns F and G. Breslow's method for ties."""

    name, integer_labels, n_classes = "cox2", False, 2

    def __init__(self, s: float = 0.5, blocks: int = 16) -> None:
        self.s, self.blocks, self.starts = s, blocks, None

    def init_score(self, y, weight=None):
        self.starts = None  # the clock belongs to the training rows; validation rows are scored with the same one
        times, _, _, block, _ = self.prepare(y)
        self.starts = np.array([times[block >= b][0] if (block >= b).any() else np.inf for b in range(self.blocks)])
        return np.zeros(2)

    def prepare(self, y):
        """Time groups, events per time, and the block and value of a(t) at every time."""
        times, group = np.unique(np.abs(y), return_inverse=True)
        d = np.bincount(group[y > 0], minlength=len(times)).astype(float)
        if self.starts is None:
            block = np.minimum(((np.cumsum(d) - d / 2) / d.sum() * self.blocks).astype(int), self.blocks - 1)
        else:
            block = np.maximum(np.searchsorted(self.starts, times, side="right") - 1, 0)
        return times, group, d, block, self.s * np.sqrt(12) * ((np.arange(self.blocks) + 0.5) / self.blocks - 0.5)

    def _hazards(self, y, raw):
        times, group, d, block, a = self.prepare(y)
        shift = raw[:, 0].max()
        for b in range(self.blocks):
            at = np.flatnonzero(block == b)
            if not d[at].any():
                continue
            risk = np.exp(np.clip(raw[:, 0] - shift + a[b] * raw[:, 1], -300, 300))
            total = np.cumsum(np.bincount(group, risk, len(times))[::-1])[::-1]
            jumps = np.zeros(len(times))
            jumps[at] = d[at] / total[at]
            yield a[b], risk, jumps, total, at, shift

    def grad_hess(self, y, raw):
        times, group, d, block, a = self.prepare(y)
        event = y > 0
        own = a[block[group]] * event
        e0 = np.zeros(len(y)); e1 = np.zeros(len(y)); e2 = np.zeros(len(y))
        for ab, risk, jumps, *_ in self._hazards(y, raw):
            m = risk * np.cumsum(jumps)[group]
            e0 += m; e1 += ab * m; e2 += ab * ab * m
        return np.column_stack([e0 - event, e1 - own]), np.column_stack([e0, e2])

    def loss(self, y, raw):
        times, group, d, block, a = self.prepare(y)
        event = y > 0
        value = -float((raw[:, 0] + a[block[group]] * raw[:, 1])[event].sum())
        for _, _, _, total, at, shift in self._hazards(y, raw):
            k = at[d[at] > 0]
            value += float(d[k] @ (np.log(total[k]) + shift))
        return value

    def transform(self, raw):
        return raw


def two_head_risk(train_y, train_raw, raw, model: TwoHeads):
    """Expected number of events over the follow-up of the training rows: one number per row that ranks whole curves."""
    out = np.zeros(len(raw))
    d = model.prepare(train_y)[2]
    later = np.cumsum(d[::-1])[::-1]
    for ab, _, jumps, _, _, shift in model._hazards(train_y, train_raw):
        out += np.exp(np.clip(raw[:, 0] - shift + ab * raw[:, 1], -300, 300)) * float(jumps @ later)
    return out


__all__ = ["AFT", "CoxMM", "Cure", "Frailty", "LogLeaf", "Offset", "SlicedCox", "TwoHeads", "cox_deviance", "expected_rank", "two_head_curves", "two_head_risk"]


class Frailty(CoxMM):
    """Cox with unobserved differences between rows: S(t|x) = (1 + theta L0(t) exp(F)) ** (-1 / theta).

    Every row carries an unseen gamma factor with mean 1 and variance theta, so a true effect fades with time. theta=0 is
    Cox, theta=1 proportional odds. Given the present scores, the expected factor of a row is (1 + theta * event) /
    (1 + theta * L0 * exp(F)); it multiplies the row's risk (EM). ``theta=None`` chooses theta by its likelihood on a grid."""

    GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)

    def __init__(self, theta: float | None = None, every: int = 10) -> None:
        super().__init__()
        self.fixed, self.every = theta, every
        self.theta, self.calls, self.history = theta or 0.0, 0, []  # history: theta of every round

    def hazard(self, y, raw, theta, steps=30):
        """Cumulative baseline hazard at every row's own time, by EM from Breslow's estimate; and the log likelihood."""
        times, group = np.unique(np.abs(y), return_inverse=True)
        event = y > 0
        d = np.bincount(group[event], minlength=len(times)).astype(float)
        shift = raw.max()
        risk, factor = np.exp(np.maximum(raw - shift, -300)), np.ones(len(y))
        for _ in range(steps if theta else 1):
            at = np.cumsum(np.bincount(group, risk * factor, len(times))[::-1])[::-1]
            jump = np.divide(d, at, out=np.zeros(len(times)), where=d > 0)
            own = np.cumsum(jump)[group]
            new = (1 + theta * event) / (1 + theta * own * risk)
            done = np.abs(new - factor).max() < 1e-6
            factor = new
            if done:
                break
        expected = own * risk
        value = np.log(jump[group][event]).sum() + np.log(risk[event]).sum()
        value -= expected.sum() if not theta else ((1 / theta + event) * np.log1p(theta * expected)).sum()
        return own, factor, float(value), np.cumsum(jump), times, shift

    def weighted_grad_hess(self, y, raw_pred, weight):
        if weight is not None and np.ptp(weight) > 0:
            raise NotImplementedError("prototype without row weights")
        if self.fixed is None and self.calls % self.every == 0:
            self.theta = max(self.GRID, key=lambda t: self.hazard(y, raw_pred, t)[2])
        self.calls += 1
        self.history.append(self.theta)
        own, factor, *_, shift = self.hazard(y, raw_pred, self.theta)
        expected = own * np.exp(np.maximum(raw_pred - shift, -300)) * factor
        return expected - (y > 0), np.maximum(expected, 1e-12)

    def loss(self, y, raw):
        """Negative log likelihood per event, with the baseline fitted on the same rows (as Cox's partial likelihood does)."""
        return -self.hazard(y, raw, self.theta)[2] / (y > 0).sum()

    def curves(self, y, train_raw, raw, times):
        *_, cumulative, at, shift = self.hazard(y, train_raw, self.theta)
        own = np.r_[0.0, cumulative][np.searchsorted(at, times, side="right")][None, :] * np.exp(raw - shift)[:, None]
        return np.exp(-own) if not self.theta else (1 + self.theta * own) ** (-1 / self.theta)


class Offset(Stateful):
    """Any loss started from a known score per row, such as a published formula or a penalised linear model.

    ``known`` maps the number of rows to that score, because an objective sees only targets and scores."""

    name = "cox"

    def __init__(self, inner, known: dict[int, np.ndarray]) -> None:
        self.inner, self.known = inner, known

    def init_score(self, y, weight=None):
        return 0.0

    def grad_hess(self, y, raw):
        return self.weighted_grad_hess(y, raw, None)

    def weighted_grad_hess(self, y, raw, weight):
        return self.inner.weighted_grad_hess(y, raw + self.known[len(y)], weight)

    def transform(self, raw):
        return raw


class SlicedCox(Stateful):
    """Cox's loss of rows that were cut at some times: every slice of time has risk sets and a baseline of its own.

    When a person's score is the same in all slices this is Cox's loss itself, so a gain can only come from effects that
    change with time. ``known`` maps the number of rows to their slices and starting scores, as in ``Offset``."""

    name = "cox"

    def __init__(self, known) -> None:
        self.known = known

    def init_score(self, y, weight=None):
        return 0.0

    def parts(self, y, raw):
        """Rows and scores of every slice that saw an event."""
        k, start = self.known[len(y)]
        for j in np.unique(k[y > 0]):
            rows = np.flatnonzero(k == j)
            yield rows, y[rows], raw[rows] + start[rows]

    def grad_hess(self, y, raw):
        g, h = np.zeros(len(y)), np.full(len(y), 1e-12)
        for rows, target, score in self.parts(y, raw):
            g[rows], h[rows] = CoxMM().grad_hess(target, score)
        return g, h

    def weighted_grad_hess(self, y, raw, weight):
        assert weight is None
        return self.grad_hess(y, raw)

    def loss(self, y, raw):
        return sum(cox_deviance(target, score) * (target > 0).sum() for _, target, score in self.parts(y, raw)) / (y > 0).sum()

    def transform(self, raw):
        return raw


def expected_rank(curves, times, everyone):
    """Risk of a row from its whole curve: the mean share of rows that outlive it. Rows without an event by the last time
    share the last places. ``everyone`` is the mean curve of the training rows at the same times."""
    step = -np.diff(np.c_[np.ones(len(curves)), curves], axis=1)
    alive = np.r_[1.0, everyone]
    return step @ (0.5 * (alive[1:] + alive[:-1])) + curves[:, -1] * everyone[-1] / 2


class Cure:
    """Whether and when in one likelihood: S(t|x) = 1 - p(x) + p(x) exp(-L0(t) exp(G(x))), logit p = F.

    Events add log(p f(t)), censored rows log(1 - p + p S(t)). ``q`` is the chance that a row will have the event, given
    what was seen; with it both parts have simple gradients (EM). After the last event a row is taken to be safe."""

    name, integer_labels, n_classes = "cure", False, 2

    def init_score(self, y, weight=None):
        t, g = np.unique(np.abs(y), return_inverse=True)
        n = np.cumsum(np.bincount(g)[::-1])[::-1]
        never = float(np.prod(1 - np.bincount(g[y > 0], minlength=len(t)) / n))
        p = np.clip(1 - never, 0.02, 0.98)
        return np.array([np.log(p / (1 - p)), 0.0])

    def latent(self, y, raw, steps=300):
        times, group = np.unique(np.abs(y), return_inverse=True)
        event = y > 0
        d = np.bincount(group[event], minlength=len(times)).astype(float)
        after = np.abs(y) >= np.abs(y[event]).max()
        p = 0.5 * (1 + np.tanh(0.5 * raw[:, 0]))
        shift = raw[:, 1].max()
        risk = np.exp(np.maximum(raw[:, 1] - shift, -300))
        q = np.where(event, 1.0, np.where(after, 0.0, p))
        for _ in range(steps):
            at = np.cumsum(np.bincount(group, risk * q, len(times))[::-1])[::-1]
            jump = np.divide(d, at, out=np.zeros(len(times)), where=d > 0)
            own = np.cumsum(jump)[group] * risk
            s = np.exp(-own)
            new = np.where(event, 1.0, np.where(after, 0.0, p * s / (1 - p + p * s)))
            done = np.abs(new - q).max() < 1e-5
            q = new
            if done:
                break
        value = np.log(p[event] * jump[group][event] * risk[event]).sum() - own[event].sum()
        rest = ~event
        value += np.log(1 - p[rest] + p[rest] * np.where(after[rest], 0.0, s[rest])).sum()
        return p, q, own, float(value), times, np.cumsum(jump), shift

    def grad_hess(self, y, raw):
        p, q, own, *_ = self.latent(y, raw)
        e = q * own
        return np.column_stack([p - q, e - (y > 0)]), np.column_stack([np.maximum(p * (1 - p), 1e-12), np.maximum(e, 1e-12)])

    def loss(self, y, raw):
        return -self.latent(y, raw)[3]

    def curves(self, y, train_raw, raw, times):
        *_, at, cumulative, shift = self.latent(y, train_raw)
        own = np.r_[0.0, cumulative][np.searchsorted(at, times, side="right")][None, :] * np.exp(raw[:, 1] - shift)[:, None]
        p = 0.5 * (1 + np.tanh(0.5 * raw[:, 0]))[:, None]
        return 1 - p + p * np.exp(-own) * (times < np.abs(y[y > 0]).max())

    def transform(self, raw):
        return raw


def two_head_curves(y, train_raw, raw, model: TwoHeads, times):
    out = np.zeros((len(raw), len(times)))
    at = model.prepare(y)[0]
    where = np.searchsorted(at, times, side="right")
    for ab, _, jumps, _, _, shift in model._hazards(y, train_raw):
        out += np.exp(np.clip(raw[:, 0] - shift + ab * raw[:, 1], -300, 300))[:, None] * np.r_[0.0, np.cumsum(jumps)][where][None, :]
    return np.exp(-out)
