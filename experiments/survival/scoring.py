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
    """Times at which curves are compared: quantiles of the training event times, up to the 90th."""
    return np.unique(np.quantile(y[y > 0], np.linspace(0.05, 0.9, k)))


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
    """Uno's C up to ``tau``: a pair counts 1 / G(t)^2 of its earlier event, so that it does not depend on the censoring."""
    t, e = np.abs(y), y > 0
    use = e & (t < tau)
    w = np.where(use, 1 / np.maximum(kaplan_meier(ytr, t, censoring=True, left=True), 0.05) ** 2, 0.0)
    num = den = 0.0
    order = np.argsort(t)
    for start in range(0, len(order), 512):
        i = order[start:start + 512]
        i = i[w[i] > 0]
        later = t[i, None] < t[None, :]
        den += float((w[i, None] * later).sum())
        num += float((w[i, None] * later * ((risk[i, None] > risk[None, :]) + 0.5 * (risk[i, None] == risk[None, :]))).sum())
    return num / den if den else np.nan


def slope(y, risk, prior=0.5):
    """Factor of the scores that fits rows not used for training, shrunken towards 1 as if from a normal prior."""
    grid = np.linspace(0.02, 2.0, 100)
    events = (y > 0).sum()
    loss = [events * cox_deviance(y, b * risk) + (b - 1) ** 2 / (2 * prior**2) for b in grid]
    return float(grid[int(np.argmin(loss))])


def ph_curves(kind, ytr, ftr, yva, fva, fte, times):
    """Curves of a risk score under proportional hazards. ``train``: Breslow on the training scores; ``slope``: the same with
    scores rescaled on the validation rows; ``marginal``: rescaled, and a baseline that makes the mean curve of the
    validation rows equal to Kaplan-Meier of all known rows."""
    b = 1.0 if kind == "train" else slope(yva, fva)
    if kind != "marginal":
        t, h = baseline_hazard(ytr, b * ftr)
        at = np.r_[0.0, h][np.searchsorted(t, times, side="right")]
        return np.exp(-at[None, :] * np.exp(b * fte)[:, None])
    target = np.clip(kaplan_meier(np.r_[ytr, yva], times), 1e-4, 1 - 1e-9)
    shift = float((b * fva).max())
    r = np.exp(b * fva - shift)
    low, high = np.full(len(times), -40.0), np.full(len(times), 40.0)
    for _ in range(60):
        mid = 0.5 * (low + high)
        mean = np.exp(-np.exp(mid)[None, :] * r[:, None]).mean(0)
        low, high = np.where(mean > target, mid, low), np.where(mean > target, high, mid)
    return np.exp(-np.exp(0.5 * (low + high))[None, :] * np.exp(b * fte - shift)[:, None])


def evaluate(ytr, yva, yte, risk, curves, times):
    out = dict(c=concordance_index(yte, risk), uno=uno(ytr, yte, risk, np.quantile(np.abs(ytr), 0.95)))
    for k, v in curves.items():
        out[f"ibs_{k}"] = brier(ytr, yte, v, times)
    return out
