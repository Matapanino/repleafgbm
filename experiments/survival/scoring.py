"""Scores and survival curves shared by every model in the comparison."""
from __future__ import annotations

import numpy as np

from repleafgbm.core.survival import baseline_hazard, concordance_index, cox_deviance


def kaplan_meier(y, at, censoring=False, left=False):
    """Kaplan-Meier curve of the events (or of the censoring) at the times ``at``; ``left``: just before them."""
    time, hit = np.abs(y), (y < 0) if censoring else (y > 0)
    t, g = np.unique(time, return_inverse=True)
    n = np.cumsum(np.bincount(g)[::-1])[::-1].astype(float)
    if censoring:  # at one time events come first, so they are no longer at risk of censoring
        n -= np.bincount(g, ~hit, len(t))
    d = np.bincount(g, hit, len(t))
    s = np.r_[1.0, np.cumprod(1 - np.divide(d, n, out=np.zeros(len(t)), where=n > 0))]
    return s[np.searchsorted(t, at, side="left" if left else "right")]


def horizons(y, k=40):
    """Times at which curves are compared: quantiles of the training event times up to the 90th, while at least a fifth
    of the rows would still be uncensored (later rows would get weights above 5, or above 25 in Uno's C)."""
    at = np.unique(np.quantile(y[y > 0], np.linspace(0.05, 0.9, k)))
    seen = kaplan_meier(y, at, censoring=True) >= 0.2
    return at[seen] if seen.sum() >= 5 else at[:5]


def brier(ytr, y, curves, times):
    """Integrated Brier score with inverse weights for the chance of not being censored; lower is better."""
    t, e = np.abs(y), y > 0
    g_row = np.maximum(kaplan_meier(ytr, t, censoring=True, left=True), 0.05)
    g_at = np.maximum(kaplan_meier(ytr, times, censoring=True), 0.05)
    out = []
    for k, u in enumerate(times):
        s = curves[:, k]
        out.append(np.mean(np.where((t <= u) & e, s**2 / g_row, 0) + np.where(t > u, (1 - s) ** 2 / g_at[k], 0)))
    return float(np.trapezoid(out, times) / (times[-1] - times[0])) if len(times) > 1 else float(out[0])


def uno(ytr, y, risk, tau):
    """Uno's C up to ``tau``: a pair counts 1 / G(t)^2 of its earlier event, so that it does not depend on the censoring.
    As in Harrell's C, a row censored at the time of an event outlived it."""
    t, e = np.abs(y), y > 0
    use = e & (t < tau) if np.isfinite(tau) else e
    w = np.where(use, 1 / np.maximum(kaplan_meier(ytr, t, censoring=True, left=True), 0.05) ** 2, 0.0)
    num = den = 0.0
    order = np.argsort(t)
    for start in range(0, len(order), 512):
        i = order[start:start + 512]
        i = i[w[i] > 0]
        later = (t[i, None] < t[None, :]) | ((t[i, None] == t[None, :]) & ~e[None, :])
        den += float((w[i, None] * later).sum())
        num += float((w[i, None] * later * ((risk[i, None] > risk[None, :]) + 0.5 * (risk[i, None] == risk[None, :]))).sum())
    return num / den if den else np.nan


def slope(y, risk, prior=0.5):
    """Factor of the scores that fits rows not used for training, shrunken towards 1 as if from a normal prior."""
    grid = np.linspace(0.02, 2.0, 100)
    events = (y > 0).sum()
    loss = [events * cox_deviance(y, b * risk) + (b - 1) ** 2 / (2 * prior**2) for b in grid]
    return float(grid[int(np.argmin(loss))])


def weibull_law(y, risk, steps=60):
    """Maximum likelihood of the cumulative hazard a * t ** k for rows with the given relative risks."""
    t, e = np.abs(y) / np.abs(y).max(), y > 0
    logs, k = np.log(t), 1.0
    for _ in range(steps):
        m = risk * t**k
        mean = (m * logs).sum() / m.sum()
        slope_k = 1 / k + logs[e].mean() - mean
        curve = -1 / k**2 - ((m * logs**2).sum() / m.sum() - mean**2)
        new = float(np.clip(k - slope_k / curve, k / 2, 2 * k))
        if abs(new - k) < 1e-10:
            break
        k = new
    scale = np.abs(y).max()
    a = e.sum() / (risk * t**k).sum()
    return lambda u: a * (np.asarray(u, float) / scale) ** k


def law_hazard(y, f, c, at):
    """Cumulative baseline hazard at the times ``at``: Breslow's estimate with ``c`` imaginary rows of mean risk, at risk for
    ever, that follow the Weibull law fitted to the same rows. c=0 is Breslow, a large c the law itself."""
    shift = f.max()
    risk = np.exp(np.maximum(f - shift, -300))
    law, c = weibull_law(y, risk), c * risk.mean()
    t, g = np.unique(np.abs(y), return_inverse=True)
    d = np.bincount(g, y > 0, len(t))
    s = np.cumsum(np.bincount(g, risk, len(t))[::-1])[::-1]  # at risk in (t[j-1], t[j]]
    at = np.asarray(at, float)
    knots = np.r_[0.0, t]
    flow = np.diff(law(knots)) * c / (c + s)
    jump = d / (c + s)
    done = np.searchsorted(t, at, side="right")
    whole = np.r_[0.0, np.cumsum(flow + jump)][done]
    here = np.r_[s, 0.0][done]  # after the last row only the law goes on
    part = (law(at) - law(knots[done])) * (c / (c + here) if c else 0.0)
    return (whole + part) * np.exp(-shift)


def law_strength(ytr, ftr, yva, fva, grid=(0, 1, 3, 10, 30, 100, 1000)):
    """The number of imaginary rows under which the validation rows are most likely, event times counted in slices."""
    edges = np.r_[0.0, np.unique(np.quantile(np.abs(ytr[ytr > 0]), np.linspace(0.1, 1, 10)))]
    t, e, best = np.abs(yva), yva > 0, None
    k = np.clip(np.searchsorted(edges, t, side="left"), 1, len(edges) - 1)
    for c in grid:
        own = law_hazard(ytr, ftr, c, t) * np.exp(fva)
        jump = np.maximum(np.diff(law_hazard(ytr, ftr, c, edges)), 1e-12)[k - 1] * np.exp(fva)
        value = own.sum() - np.log(jump[e]).sum()
        if best is None or value < best[0] - 1e-9:
            best = (value, c)
    return best[1]


def breslow_curves(ytr, ftr, f, times):
    """Curves of a risk score under proportional hazards, with the baseline of the training scores."""
    t, h = baseline_hazard(ytr, ftr)
    at = np.r_[0.0, h][np.searchsorted(t, times, side="right")]
    return np.exp(-np.minimum(at[None, :] * np.exp(np.minimum(f, 700.0))[:, None], 700.0))


def law_curves(ytr, ftr, yva, fva, f, times):
    """The same with scores rescaled on the validation rows and a Weibull law mixed into the baseline."""
    b = slope(yva, fva)
    c = law_strength(ytr, b * ftr, yva, b * fva)
    return np.exp(-law_hazard(ytr, b * ftr, c, times)[None, :] * np.exp(b * f)[:, None])


def grouped_nll(y, curves, times):
    """Mean negative log likelihood of what is known of every row. A proper score of whole curves that needs no model of the censoring."""
    return float(-np.log(grouped_chance(y, curves, times)).mean())


def grouped_chance(y, curves, times):
    """The chance a curve gave to what is known of its row: the slice between two of ``times`` that holds its event, or that it outlived them."""
    t, e = np.abs(y), y > 0
    s = np.c_[np.ones(len(curves)), curves, np.zeros(len(curves))]
    n = np.arange(len(y))
    k = np.searchsorted(times, t, side="left")  # an event lies in (times[k-1], times[k]]
    past = np.searchsorted(times, t, side="right")  # and a censored row outlived the last time up to its own
    late = k == len(times)
    p = np.where(e & ~late, s[n, k] - s[n, np.minimum(k + 1, len(times))], s[n, np.where(late, len(times), past)])
    return np.maximum(p, 1e-5)


def recalibrate(val, test, ytr, yva, times, prior=0.5):
    """The same repair for the curves of every model, learned on the validation rows. Differences between rows (on the scale
    log(-log S)) are multiplied by one factor, and one shift per time makes the mean curve equal Kaplan-Meier's of all known rows."""
    target = np.clip(kaplan_meier(np.r_[ytr, yva], times), 1e-4, 1 - 1e-6)

    def logs(s):
        return np.log(np.clip(-np.log(np.clip(s, 1e-300, 1.0)), 1e-9, 700.0))

    a = logs(val)
    centre = a.mean(0)
    a = a - centre

    def curves(b, x=None):
        low, high = np.full(len(times), -40.0), np.full(len(times), 40.0)
        for _ in range(36):
            mid = 0.5 * (low + high)
            more = np.exp(-np.exp(np.minimum(mid + b * a, 7.0))).mean(0) > target
            low, high = np.where(more, mid, low), np.where(more, high, mid)
        s = np.exp(-np.exp(np.minimum(0.5 * (low + high) + b * (a if x is None else x), 7.0)))
        return np.minimum.accumulate(s, axis=1)  # a factor on curves of different shapes can make one of them rise

    def loss(b):
        return len(yva) * grouped_nll(yva, curves(b), times) + (b - 1) ** 2 / (2 * prior**2)

    best = min(np.arange(0.1, 2.6, 0.2), key=loss)
    best = min(np.arange(max(best - 0.16, 0.02), best + 0.17, 0.04), key=loss)
    return curves(best, logs(test) - centre), float(best)


def evaluate(ytr, yva, yte, risk, own, main, times):
    """``ibs`` and ``nll`` score the recalibrated curves, ``ibs_own`` the model's own; ``_km`` is the curve without features."""
    km = np.tile(kaplan_meier(np.r_[ytr, yva], times), (len(yte), 1))
    return dict(c=concordance_index(yte, risk), uno=uno(ytr, yte, risk, times[-1]), ibs=brier(ytr, yte, main, times), nll=grouped_nll(yte, main, times),
                ibs_own=brier(ytr, yte, own, times), ibs_km=brier(ytr, yte, km, times), nll_km=grouped_nll(yte, km, times))
