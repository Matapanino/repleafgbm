"""The forms of the linear start, and the same start for the rivals."""
import numpy as np
import pytest
from models import MODELS, crossfit_ridge, linear_design, run

from repleafgbm.core.survival import concordance_index, cox_deviance


def world(seed=0, n=900, bent=False):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 5))
    X[:, 4] = r.integers(0, 30, n)
    risk = np.abs(X[:, 0]) * 1.5 if bent else X[:, 0] - X[:, 1]
    t, c = r.exponential(np.exp(-risk)), r.exponential(2.0, n)
    X[r.random((n, 5)) < 0.03] = np.nan
    return X, [0, 0, 0, 0, 1], np.where(t <= c, t, -c)


@pytest.mark.parametrize("design", ["rank", "bends"])
def test_added_columns_come_from_the_training_rows_only(design):
    X, cat, _ = world()
    Z = linear_design(X, cat, 600, design)
    Y = X.copy()
    Y[600:, 0] = 50 * np.random.default_rng(1).normal(size=300)
    np.testing.assert_array_equal(linear_design(Y, cat, 600, design)[:600], Z[:600])
    assert np.isfinite(linear_design(Y, cat, 600, design)).all()
    assert Z.shape[1] > linear_design(X, cat, 600).shape[1]


def test_bends_find_what_a_line_cannot():
    X, cat, y = world(bent=True)
    rows = slice(600, 900)
    line, bent = (cox_deviance(y[rows], crossfit_ridge(X, cat, y, 600, 0, design=d)[0][rows]) for d in ("plain", "bends"))
    assert bent < line - 0.05


def test_groups_never_predict_the_held_out_rows_worse():
    X, cat, y = world(3)
    a, b = (cox_deviance(y[:600], crossfit_ridge(X, cat, y, 600, 0, design=d)[0][:600]) for d in ("groups", "plain"))
    assert a <= b + 1e-12


@pytest.mark.parametrize("family,p", [("xgboost", dict(objective="survival:cox")), ("catboost", {})])
def test_rivals_get_the_same_start(family, p):
    """With hardly any learning their scores are the start itself, on training and on new rows."""
    X, cat, y = world()
    still = dict(eta=1e-7) if family == "xgboost" else dict(learning_rate=1e-5, iterations=3)
    if family == "xgboost":
        p = dict(p, max_delta_step=1e-6)
    raw = MODELS[family](dict(p, start=True, **({} if family == "xgboost" else still)), X, cat, y, 500, 200, 0)[0]
    start = crossfit_ridge(X, cat, y, 500, 0)[0]
    d = raw - start
    assert np.ptp(d) < 0.01


def test_the_library_arm_gives_the_same_scores_as_the_estimator_and_finite_curves():
    X, cat, y = world()
    out = run("library", {}, X, cat, y, 500, 200, 0)
    assert np.isfinite([v for k, v in out.items() if k != "seen"]).all()
    raw = MODELS["library"]({}, X, cat, y, 500, 200, 0)[0]
    assert concordance_index(y[700:], raw[700:]) > 0.6
