import numpy as np
import pytest
from models import crossfit_ridge, fit_hazard, fit_repleaf, linear_design, ridge_cox
from scoring import brier, grouped_nll, horizons, kaplan_meier, law_hazard, recalibrate, uno, weibull_law
from smoke import table


def test_scores_agree_with_scikit_survival_or_with_hand_counts():
    y = np.array([3.0, -2.0, 5.0, 5.0, -7.0, 1.0])
    np.testing.assert_allclose(kaplan_meier(y, np.array([0.5, 1, 3, 5, 9])), [1, 5 / 6, 5 / 6 * 3 / 4, 5 / 6 * 3 / 4 / 3, 5 / 6 * 3 / 4 / 3])
    # censoring: one of five at time 2, one of one at time 7
    np.testing.assert_allclose(kaplan_meier(y, np.array([1, 2, 6, 7]), censoring=True), [1, 0.8, 0.8, 0])
    sksurv = pytest.importorskip("sksurv.metrics")
    X, cat, y = table(1, 300)
    pack = lambda v: np.array([(a > 0, abs(a)) for a in v], dtype=[("e", bool), ("t", float)])  # noqa: E731
    risk = np.nan_to_num(X[:, 0])
    assert uno(y, y, risk, 8.0) == pytest.approx(sksurv.concordance_index_ipcw(pack(y), pack(y), risk, tau=8.0)[0], abs=1e-6)
    at = np.linspace(1, 8, 9)
    c = np.exp(-at[None, :] / 9 * np.exp(risk)[:, None])
    assert brier(y, y, c, at) == pytest.approx(sksurv.integrated_brier_score(pack(y), pack(y), c, at), abs=1e-6)


def test_without_trees_the_hazard_model_is_cox_with_its_starting_score():
    X, cat, y = table(2, 500)
    raw, info = fit_hazard(dict(start="ridge", learning_rate=1e-12), X, cat, y, 300, 90, 0)
    f0 = crossfit_ridge(X, cat, y, 300, 0)[0]
    at = np.quantile(y[y > 0], [0.2, 0.5, 0.8])
    c = info["curves"](np.arange(500), at)
    logs = np.log(-np.log(c))
    rel = logs - logs[:, :1]
    np.testing.assert_allclose(rel, rel[:1].repeat(500, 0), atol=1e-8)  # proportional hazards
    assert np.corrcoef(logs[:, 0], f0)[0, 1] > 0.999999
    assert (np.diff(c, axis=1) < 0).all()


def test_a_starting_score_never_saw_the_row_it_scores():
    X, cat, y = table(3, 400)
    a, penalty = crossfit_ridge(X, cat, y, 300, 0)
    y2 = y.copy()
    y2[5] = y2[5] * 1.2
    b, same = crossfit_ridge(X, cat, y2, 300, 0)
    assert penalty == same and np.abs(a[:300] - b[:300]).max() > 1e-4
    assert a[5] == pytest.approx(b[5], abs=1e-9)


def test_uno_counts_rows_censored_at_the_time_of_an_event():
    y = np.array([2.0, -2.0, 3.0, -4.0])
    assert uno(y, y, np.array([1.0, 0.0, 0.5, 0.0]), 9.0) == 1.0
    assert uno(y, y, np.array([0.0, 1.0, -0.5, -1.0]), 9.0) < 1.0


def test_the_linear_model_never_raises_its_loss():
    """The bound of Cox's loss holds near the present point only, so a full step can overshoot."""
    from repleafgbm.core.survival import cox_deviance

    Z = np.r_[1.0, 1.0, np.zeros(20)][:, None]
    y = np.r_[1.0, -5.0, 2.0, 3.0, 4.0, np.full(17, -5.0)]
    b = ridge_cox(Z, y, 1e-9)
    around = [4 * cox_deviance(y, Z @ (b + d)) for d in (-0.01, 0.0, 0.01)]
    assert around[1] < 4 * cox_deviance(y, 0 * y) and around[1] <= min(around[0], around[2]) + 1e-9


def test_frequent_levels_and_missing_values_are_seen_by_the_linear_model():
    r = np.random.default_rng(0)
    x = np.where(r.random(2000) < 0.3, 180, r.integers(0, 200, 2000)).astype(float)
    x[:100] = np.nan
    Z = linear_design(x[:, None], [1], 2000)
    for special in (x == 180, np.isnan(x)):
        assert max(abs(np.corrcoef(Z[:, j], special)[0, 1]) for j in range(Z.shape[1])) > 0.999


def test_recalibration_repairs_a_wrong_slope_and_a_wrong_baseline():
    r = np.random.default_rng(1)
    f = r.normal(size=6000)
    t, c = r.exponential(size=6000) * np.exp(-f), r.exponential(3, 6000)
    y = np.where(t <= c, t, -c)
    at = horizons(y[:2000])
    truth = np.exp(-at[None, :] * np.exp(f)[:, None])
    for power, factor in ((2.5, 0.2), (0.6, 3.0), (1.0, 1.0)):
        wrong = np.exp(-factor * at[None, :] ** 0.7 * np.exp(power * f)[:, None])
        fixed, b = recalibrate(wrong[2000:4000], wrong[4000:], y[:2000], y[2000:4000], at)
        assert b == pytest.approx(1 / power, rel=0.15)
        assert np.abs(fixed - truth[4000:]).mean() < 0.02
        assert grouped_nll(y[4000:], fixed, at) < grouped_nll(y[4000:], wrong[4000:], at) + 0.003


def test_frailty_curves_use_the_theta_of_the_best_round():
    X, cat, y = table(6, 500)
    raw, info = fit_repleaf(dict(loss="frailty"), X, cat, y, 300, 100, 0)
    model = info["objective"]
    assert model.theta == model.history[info["rounds"] - 1] and len(model.history) >= info["rounds"]


def test_the_linear_model_agrees_with_scikit_survival():
    pytest.importorskip("sksurv")
    from sksurv.linear_model import CoxPHSurvivalAnalysis

    X, cat, y = table(4, 300)
    Z = linear_design(X, cat, 300)
    target = np.array([(v > 0, abs(v)) for v in y], dtype=[("e", bool), ("t", float)])
    theirs = CoxPHSurvivalAnalysis(alpha=5.0, ties="breslow", tol=1e-12, n_iter=200).fit(Z, target).coef_
    np.testing.assert_allclose(ridge_cox(Z, y, 5.0), theirs, atol=1e-4)


def test_the_law_is_mixed_in_like_imaginary_rows():
    from repleafgbm.core.survival import log_baseline_hazard

    r = np.random.default_rng(0)
    f = r.normal(size=4000)
    t = (r.exponential(size=4000) * np.exp(-f)) ** (1 / 1.7) * 5
    c = r.uniform(0, 12, 4000)
    y = np.where(t <= c, t, -c)
    at = np.linspace(0.2, 9, 30)
    truth = (at / 5) ** 1.7
    np.testing.assert_allclose(weibull_law(y, np.exp(f))(at), truth, rtol=0.12)
    few, g = y[:300], f[:300]
    times, h = log_baseline_hazard(np.round(few, 6), g)
    once = np.unique(np.abs(few)).size == 300  # without ties Efron's and Breslow's methods agree
    assert once
    np.testing.assert_allclose(law_hazard(few, g, 0, at), np.r_[0.0, np.exp(h)][np.searchsorted(times, at, side="right")], rtol=1e-3)
    np.testing.assert_allclose(law_hazard(few, g, 1e9, at), weibull_law(few, np.exp(g))(at), rtol=1e-3)
    for k in (0, 5, 1e9):
        assert (np.diff(law_hazard(few, g, k, np.linspace(0, 20, 200))) >= -1e-12).all()
