import numpy as np
import pytest
from models import crossfit_ridge, fit_hazard
from scoring import brier, kaplan_meier, law_hazard, uno, weibull_law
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
    a = crossfit_ridge(X, cat, y, 300, 0)[0]
    y2 = y.copy()
    y2[5] = y2[5] * 3
    b = crossfit_ridge(X, cat, y2, 300, 0)[0]
    assert abs(a[5] - b[5]) < 0.05 and np.abs(a[:300] - b[:300]).max() > 0


def test_the_linear_model_agrees_with_scikit_survival():
    pytest.importorskip("sksurv")
    from models import linear_design, ridge_cox
    from sksurv.linear_model import CoxPHSurvivalAnalysis

    X, cat, y = table(4, 300)
    Z = linear_design(X, cat, 300)
    target = np.array([(v > 0, abs(v)) for v in y], dtype=[("e", bool), ("t", float)])
    theirs = CoxPHSurvivalAnalysis(alpha=5.0, ties="breslow", tol=1e-12, n_iter=200).fit(Z, target).coef_
    np.testing.assert_allclose(ridge_cox(Z, y, 5.0), theirs, atol=1e-4)


def test_the_law_is_mixed_in_like_imaginary_rows():
    from repleafgbm.core.survival import baseline_hazard

    r = np.random.default_rng(0)
    f = r.normal(size=4000)
    t = (r.exponential(size=4000) * np.exp(-f)) ** (1 / 1.7) * 5
    c = r.uniform(0, 12, 4000)
    y = np.where(t <= c, t, -c)
    at = np.linspace(0.2, 9, 30)
    truth = (at / 5) ** 1.7
    np.testing.assert_allclose(weibull_law(y, np.exp(f))(at), truth, rtol=0.12)
    few, g = y[:300], f[:300]
    times, h = baseline_hazard(np.round(few, 6), g)
    once = np.unique(np.abs(few)).size == 300  # without ties Efron's and Breslow's methods agree
    assert once
    np.testing.assert_allclose(law_hazard(few, g, 0, at), np.r_[0.0, h][np.searchsorted(times, at, side="right")], rtol=1e-3)
    np.testing.assert_allclose(law_hazard(few, g, 1e9, at), weibull_law(few, np.exp(g))(at), rtol=1e-3)
    for k in (0, 5, 1e9):
        assert (np.diff(law_hazard(few, g, k, np.linspace(0, 20, 200))) >= -1e-12).all()
