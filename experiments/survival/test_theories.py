import numpy as np
import pytest
from candidates import CoxMM, LogLeaf, TwoHeads, two_head_curves
from scoring import brier, kaplan_meier
from test_candidates import data
from theories import FirstHitting, OwnLaw, Pull, SlopeLeaf, TimedChance, seen_by

from repleafgbm.core.survival import cox_deviance


def slopes(loss, raw, i, k, e=1e-5):
    d = np.zeros_like(raw)
    d[i, k] = e
    return (loss(raw + d) - loss(raw - d)) / (2 * e)


def test_drifting_health_has_the_right_derivatives_and_fits_the_whole_table_at_the_start():
    y, r = data(3, 80)
    m = FirstHitting()
    m.init_score(y)
    t = np.unique(np.abs(y))
    raw = np.column_stack([r.normal(size=80) * 0.8, r.normal(size=80) * 0.8])
    g, h = m.grad_hess(y, raw)
    for i in range(0, 80, 5):
        for k in range(2):
            assert g[i, k] == pytest.approx(slopes(lambda a: m.loss(y, a), raw, i, k), rel=1e-4, abs=1e-5)
    assert (h > 0).all() and np.isfinite(h).all()
    own = m.curves(np.zeros((1, 2)), t)[0]
    middle = 0.5 * (kaplan_meier(y, t) + kaplan_meier(y, t, left=True))
    dead = np.isin(t, y[y > 0])
    np.testing.assert_allclose(own[dead], middle[dead], atol=1e-3)


def test_drifting_health_density_is_the_slope_of_its_survival():
    m, tau, e = FirstHitting(), np.array([0.05, 0.3, 1.0, 4.0, 40.0]), 1e-5
    for f, g in ((0.0, 0.0), (0.7, 0.5), (-0.5, 1.8), (1.0, -2.0)):
        s = lambda u: np.exp(m.log_survival(u, f, g))  # noqa: B023, E731
        start, drift = np.exp(f), g - 1
        density = start / np.sqrt(2 * np.pi * tau**3) * np.exp(-((start + drift * tau) ** 2) / (2 * tau))
        np.testing.assert_allclose((s(tau * (1 - e)) - s(tau * (1 + e))) / (2 * e * tau), density, rtol=1e-4, atol=1e-9)
    assert np.exp(m.log_survival(np.array([1e6]), 0.5, 2.0))[0] == pytest.approx(1 - np.exp(-2 * np.exp(0.5)), abs=1e-6)  # never


def test_extreme_scores_stay_finite():
    y, r = data(4, 200)
    m = FirstHitting()
    m.init_score(y)
    g, h = m.grad_hess(y, r.normal(size=(200, 2)) * 15)
    assert np.isfinite(g).all() and np.isfinite(h).all() and (h > 0).all()


@pytest.mark.parametrize("clock", ["log", "time"])
def test_own_laws_have_the_right_derivatives_and_contain_cox(clock):
    y, r = data(5, 70)
    m = OwnLaw(clock=clock)
    m.init_score(y)
    raw = r.normal(size=(70, 2))
    g, _ = m.grad_hess(y, raw)
    for i in range(0, 70, 6):
        for k in range(2):
            assert g[i, k] == pytest.approx(slopes(lambda a: m.loss(y, a), raw, i, k), rel=1e-4, abs=1e-5)
    assert (np.diff(m.values) >= 0).all() and np.ptp(m.values) > 0.5
    flat = np.column_stack([raw[:, 0], np.zeros(70)])
    np.testing.assert_allclose(two_head_curves(y, flat, flat, m, np.array([2.0, 5.0])), two_head_curves(y, flat, flat, TwoHeads(), np.array([2.0, 5.0])))


def test_imaginary_events_pull_towards_the_formula_and_vanish_there():
    y, r = data(6)
    s, f = r.normal(size=60), r.normal(size=60)
    m = Pull(30.0, {60: s})
    g, h = m.grad_hess(y, f)
    eta = 30 / (y > 0).sum()
    e, es, o = CoxMM().grad_hess(y, f)[1], CoxMM().grad_hess(y, s)[1], y > 0
    np.testing.assert_allclose(g, e - o + eta * (e - es))
    np.testing.assert_allclose(m.grad_hess(y, s)[0], CoxMM().grad_hess(y, s)[0])  # nothing to add where both agree
    rows = np.arange(20)
    assert LogLeaf(l2=2.0).fit_leaves([rows], g, h).bias[0] == pytest.approx(np.log((o[rows].sum() + eta * es[rows].sum() + 2) / ((1 + eta) * e[rows].sum() + 2)))
    far = Pull(1e9, {60: s})
    for _ in range(200):
        g, h = far.grad_hess(y, f)
        f = f + np.log(np.maximum(1 - g / h, 1e-9))
    seen = es > 1e-9  # rows censored before the first event do not matter
    assert np.ptp((f - s)[seen]) < 1e-3
    assert cox_deviance(y, f) == pytest.approx(cox_deviance(y, s), abs=1e-3)


def test_slope_leaf_solves_its_least_squares_problem():
    r = np.random.default_rng(0)
    Z, g, h = r.normal(size=(50, 3)), r.normal(size=50), r.uniform(0.1, 2, 50)
    out = SlopeLeaf(0.0, 0.0).fit_leaves([np.arange(50)], g, h, Z)
    A = np.column_stack([np.ones(50), Z[:, 2]])
    np.testing.assert_allclose([out.bias[0], out.weights[0, 2]], np.linalg.solve(A.T @ (h[:, None] * A), -A.T @ g))
    assert (out.weights[0, :2] == 0).all()


def test_repeated_rows_carry_the_weights_of_the_brier_score():
    y, r = data(7, 90)
    times = np.array([2.0, 4.0, 7.0, 9.0])
    i, k, state, w = seen_by(y, y, times)
    curves = np.sort(r.random((90, 4)))[:, ::-1]
    mine = np.bincount(k, w * (state - (1 - curves[i, k])) ** 2, 4) / 90
    assert np.trapezoid(mine, times) / 7 == pytest.approx(brier(y, y, curves, times))
    m = TimedChance()
    m.known[len(i)] = (w, r.normal(size=len(i)))
    raw = r.normal(size=len(i))
    g, _ = m.grad_hess(state, raw)
    d = np.zeros(len(i)); d[3] = 1e-5
    assert g[3] / w.sum() == pytest.approx((m.loss(state, raw + d) - m.loss(state, raw - d)) / 2e-5, rel=1e-5)


def test_a_mixture_prefers_the_theory_that_explains_the_rows():
    import models
    from smoke import table

    X, cat, y = table(1, 600)
    y = y / np.median(np.abs(y))
    good, bad = ["ridge", {}], ["ridge", {}]
    noise = np.random.default_rng(0).normal(size=600) * 2
    models.MODELS["noise"] = lambda p, *a: (noise, dict(rounds=1, valid=0.0))
    try:
        raw, info = models.fit_mixture(dict(members=[good, ["noise", {}]]), X, cat, y, 300, 150, 0)
        sure = models.fit_mixture(dict(members=[good, ["noise", {}]], prior=0.0), X, cat, y, 300, 150, 0)[1]
        same = models.fit_mixture(dict(members=[good, bad]), X, cat, y, 300, 150, 0)[1]
    finally:
        del models.MODELS["noise"]
    assert 0.5 < info["picked"] < sure["picked"] and sure["picked"] > 0.99 and raw.shape == (600, 2) and same["picked"] == pytest.approx(0.5)
    c = info["curves"](np.arange(5), np.array([0.5, 1.0, 2.0]))
    assert (np.diff(c, axis=1) <= 0).all() and ((c > 0) & (c < 1)).all()
