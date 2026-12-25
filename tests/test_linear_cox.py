"""The linear Cox model that survival boosting starts from."""

import time

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from repleafgbm import RepLeafDataset, RepLeafRegressor
from repleafgbm.core.linear_cox import LinearCox, _curvature, ridge_cox
from repleafgbm.core.survival import CoxPH, _RiskSets, concordance_index, cox_deviance
from repleafgbm.survival import RepLeafSurvival

NUMBERS = np.zeros(0, int)


def _linear_world(n=300, p=6, seed=0, effects=2):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, p))
    risk = (X[:, :effects] * np.resize([1.0, -1.0], effects)).sum(axis=1) / effects**0.5
    t = r.exponential(np.exp(-risk)) + 1e-9
    c = r.exponential(2.0, n) + 1e-9
    return X, np.where(t <= c, t, -c), risk


def test_ridge_solves_its_equation_with_ties_and_weights():
    X, y, _ = _linear_world()
    y = np.sign(y) * np.ceil(np.abs(y) * 5)
    w = np.random.default_rng(1).uniform(0.2, 3, len(y))
    b = ridge_cox(X, y, w, 7.0)
    grad = CoxPH().weighted_grad_hess(y, X @ b, w)[0]
    assert np.abs(X.T @ grad + 7.0 * b).max() < 1e-3
    assert np.abs(b[0]) > 0.3


@pytest.mark.parametrize("tied", [False, True])
def test_curvature_is_the_derivative_of_the_gradient(tied):
    X, y, _ = _linear_world(n=60, p=3)
    y = np.sign(y) * np.ceil(np.abs(y) * 4) if tied else y
    w = np.random.default_rng(1).uniform(0.2, 3, len(y))
    b, e = np.array([0.5, -0.2, 0.1]), 1e-5

    def gradient(b):
        return X.T @ CoxPH().weighted_grad_hess(y, X @ b, w)[0]

    s = _RiskSets(y, X @ b, w)
    want = [(gradient(b + e * d) - gradient(b - e * d)) / (2 * e) for d in np.eye(3)]
    np.testing.assert_allclose(_curvature(X, s, s.expected_events()), want, rtol=1e-6)


def test_perfectly_separated_rows_and_more_columns_than_rows_are_fitted_fast():
    X, y, _ = _linear_world(n=2000, p=3)
    X[:200, 2], y[:200] = 100.0, 1e-6 * np.arange(1, 201)
    begin = time.perf_counter()
    model = LinearCox()
    assert np.isfinite(model.fit(X, NUMBERS, y, None, seed=0)).all()
    wide = np.random.default_rng(0).normal(size=(200, 3000))
    t = np.exp(-2 * wide[:, 0]) * np.random.default_rng(1).exponential(size=200) + 1e-9
    b = LinearCox()
    scores = b.fit(wide, NUMBERS, t, None, seed=0)
    assert time.perf_counter() - begin < 20
    assert b.coef_.shape == (3000,) and np.argmax(np.abs(b.coef_)) == 0
    assert np.isfinite(scores).all()


def test_training_scores_come_from_models_that_did_not_see_the_row():
    """Among much noise, a model looks better on its own rows than the scores given to the trees."""
    r = np.random.default_rng(2)
    X = r.normal(size=(150, 40))
    t = r.exponential(np.exp(-0.7 * X[:, 0])) + 1e-9
    model = LinearCox()
    scores = model.fit(X, NUMBERS, t, None, seed=0)
    seen = concordance_index(t, X @ ridge_cox(X, t, np.ones(150), model.penalty_))
    assert concordance_index(t, scores) < seen - 0.05


def test_the_scores_find_a_linear_effect():
    X, y, risk = _linear_world()
    model = LinearCox()
    scores = model.fit(X, NUMBERS, y, None, seed=0)
    Xt, yt, _ = _linear_world(seed=5)
    assert np.corrcoef(scores, risk)[0, 1] > 0.9
    assert cox_deviance(yt, model.predict(Xt)) < cox_deviance(yt, np.zeros(len(yt))) - 0.1


def test_only_the_ratios_of_weights_matter_and_weight_zero_drops_a_row():
    X, y, _ = _linear_world()
    w = np.random.default_rng(3).uniform(0.5, 2, len(y))
    a, b = LinearCox(), LinearCox()
    one, other = (m.fit(X, NUMBERS, y, k * w, seed=0) for m, k in ((a, 1), (b, 50)))
    np.testing.assert_allclose(one, other, atol=1e-6)
    keep = np.arange(len(y)) % 4 != 0
    c, d = LinearCox(), LinearCox()
    some = c.fit(X, NUMBERS, y, np.where(keep, w, 0.0), seed=0)
    fewer = d.fit(X[keep], NUMBERS, y[keep], w[keep], seed=0)
    np.testing.assert_allclose(some[keep], fewer, atol=1e-6)
    np.testing.assert_allclose(c.predict(X), d.predict(X), atol=1e-6)
    np.testing.assert_allclose(some[~keep], c.predict(X[~keep]))


def test_missing_infinite_rare_and_unseen_values():
    X, y, _ = _linear_world(p=3)
    X[:, 2] = np.random.default_rng(4).integers(0, 80, len(y))
    X[::7, 0], X[::11, 2] = np.nan, np.nan
    X[3, 1], X[4, 1] = np.inf, -np.inf
    model = LinearCox()
    assert np.isfinite(model.fit(X, np.array([2]), y, None, seed=0)).all()
    new = np.array([[np.nan, np.inf, np.nan], [0.0, 0.0, 999.0], [1e30, -1e30, 3.0]])
    assert np.isfinite(model.predict(new)).all()


@pytest.mark.parametrize("events", [1, 2, 4])
def test_very_few_events(events):
    X, _, _ = _linear_world(n=40)
    y = -np.arange(1.0, 41.0)
    y[5:5 + events] *= -1
    model = LinearCox()
    assert np.isfinite(model.fit(X, NUMBERS, y, None, seed=0)).all()
    assert np.isfinite(model.predict(X)).all()


def test_the_unit_of_a_column_does_not_matter():
    X, y, _ = _linear_world()
    a, b = LinearCox(), LinearCox()
    want = a.fit(X, NUMBERS, y, None, seed=0)
    np.testing.assert_allclose(b.fit(X * 1e-12, NUMBERS, y, None, seed=0), want, atol=1e-6)


def _line(X, y, categorical=NUMBERS, weight=None):
    model = LinearCox()
    model.fit(X, np.asarray(categorical, int), y, weight, seed=0)
    return model


def test_one_mistyped_cell_does_not_hide_its_column():
    X, y, _ = _linear_world(n=1000)
    bad = X.copy()
    bad[0, 0] = 1e6
    want = _line(X, y)
    got = _line(bad, y).predict(X)
    np.testing.assert_allclose(got, want.predict(X), atol=0.35)
    # Without a cell that far out nothing is cut twice.
    assert want.columns_[0]["scale"] == X[:, 0].std()


def test_copies_of_a_row_stay_in_one_fold():
    r = np.random.default_rng(0)
    X = np.repeat(r.normal(size=(200, 50)), 5, axis=0)
    y = np.repeat(r.exponential(size=200) + 1e-9, 5)
    X_new, y_new = r.normal(size=(4000, 50)), r.exponential(size=4000) + 1e-9
    loss = cox_deviance(y_new, _line(X, y).predict(X_new))
    assert loss < cox_deviance(y_new, np.zeros(4000)) + 0.02


def test_with_many_columns_new_rows_get_scores_of_the_same_size():
    """Models of four fifths of the rows find less of the signal than one of all rows would."""
    r = np.random.default_rng(0)
    X = r.normal(size=(3300, 600))
    t = r.exponential(np.exp(-2 * X[:, 0])) + 1e-9
    model = LinearCox()
    seen = model.fit(X[:300], NUMBERS, t[:300], None, seed=0)
    new = model.predict(X[300:])
    assert new.std() == pytest.approx(seen.std(), rel=0.1)
    assert abs(seen.mean()) < 0.1 * seen.std()


def test_no_effect_is_a_candidate():
    r = np.random.default_rng(1)
    X, y = r.normal(size=(200, 30)), r.exponential(size=200) + 1e-9
    model = LinearCox()
    scores = model.fit(X, NUMBERS, y, None, seed=0)
    assert (scores == 0).all() and (model.predict(X) == 0).all()
    assert model.penalty_ is None


def test_heavy_censored_rows_do_not_weaken_the_line():
    """A case-cohort sample: every event, and few of the other rows with large weights."""
    r = np.random.default_rng(0)
    X = np.r_[r.normal(1, 1, (300, 1)), r.normal(0, 1, (300, 1))]
    y = np.r_[r.uniform(0.1, 10, 300), np.full(300, -10.0)]
    w = np.r_[np.ones(300), np.full(300, 1e4)]
    assert _line(X, y, weight=w).coef_[0] / X.std() > 0.8  # the truth is 1


def test_many_columns_of_many_levels_share_a_budget():
    r = np.random.default_rng(0)
    codes = r.integers(0, 1000, (3000, 60)).astype(float)
    codes[:, 0] = r.integers(0, 2, 3000)
    y = np.where(r.random(3000) < 0.6, 1, -1) * r.exponential(np.exp(-codes[:, 0]))
    model = _line(codes, y, range(60))
    assert len(model.columns_) < 700
    assert model.predict(codes).std() > 0.2


def test_long_tables_choose_the_penalty_on_a_sample(monkeypatch):
    import repleafgbm.core.linear_cox as module

    X, y, risk = _linear_world(n=4000)
    whole = _line(X, y)
    monkeypatch.setattr(module, "SEARCH_CELLS", 1000 * X.shape[1])
    monkeypatch.setattr(module, "SEARCH_ROWS", 1000)
    sample = LinearCox()
    scores = sample.fit(X, NUMBERS, y, None, seed=0)
    np.testing.assert_allclose(sample.coef_, whole.coef_, atol=0.02)
    assert np.corrcoef(scores, risk)[0, 1] > 0.98
    assert not np.allclose(scores, sample.predict(X))  # still from models that did not see the row


def test_columns_without_information_give_no_score():
    y = np.arange(1.0, 31.0)
    model = LinearCox()
    np.testing.assert_array_equal(model.fit(np.ones((30, 2)), NUMBERS, y, None, seed=0), 0.0)
    np.testing.assert_array_equal(model.predict(np.zeros((3, 2))), 0.0)


# The estimator ---------------------------------------------------------------


def _frame(n=300, seed=0, effects=2):
    X, y, _ = _linear_world(n, seed=seed, effects=effects)
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])
    df["level"] = np.random.default_rng(seed).choice(["a", "b", "c"], n)
    return df, pd.DataFrame({"event": y > 0, "time": np.abs(y)})


COMMON = dict(leaf_model="constant", num_leaves=4, learning_rate=0.05, n_estimators=60)


def test_a_missing_eval_set_is_reported_before_anything_is_fitted(monkeypatch):
    monkeypatch.setattr(LinearCox, "fit", lambda *a, **k: pytest.fail("the line was fitted first"))
    X, y, _ = _linear_world()
    with pytest.raises(ValueError, match="eval_set"):
        RepLeafSurvival(early_stopping_rounds=5).fit(X, y)


def test_the_start_is_on_by_default_and_helps_where_the_truth_is_linear():
    (X, y), (Xt, yt) = _frame(effects=6), _frame(2000, 1, effects=6)
    on, off = RepLeafSurvival(**COMMON), RepLeafSurvival(linear_start=False, **COMMON)
    assert on.fit(X, y).score(Xt, yt) > off.fit(X, y).score(Xt, yt) + 0.01
    assert on.linear_start_ is not None and off.linear_start_ is None


def test_trees_learn_what_the_line_cannot():
    r = np.random.default_rng(6)
    X = r.normal(size=(1500, 3))
    risk = X[:, 0] + 2.0 * (np.abs(X[:, 1]) > 1)
    y = r.exponential(np.exp(-risk)) + 1e-9
    frame = pd.DataFrame({"event": np.r_[False, np.ones(1499, bool)], "time": y})
    m = RepLeafSurvival(**COMMON).fit(X[:1000], frame[:1000])
    line = m.linear_start_.predict(X[1000:])
    assert m.score(X[1000:], frame[1000:]) > concordance_index(y[1000:], line) + 0.03


def test_early_stopping_may_keep_no_tree_at_all(capsys):
    """The line says all there is, so trees can only add noise; then none is kept."""
    (X, y), (Xv, yv) = _frame(400, 3), _frame(4000, 4)
    kw = {**COMMON, "num_leaves": 31, "learning_rate": 0.5, "min_samples_leaf": 2}
    m = RepLeafSurvival(early_stopping_rounds=5, verbose=1, **kw).fit(X, y, eval_set=[(Xv, yv)])
    assert m.best_iteration_ == 0
    encoded = RepLeafDataset(Xv, metadata=m.metadata_)._X_raw
    np.testing.assert_allclose(m.predict(Xv), m.linear_start_.predict(encoded))
    again = RepLeafSurvival(early_stopping_rounds=5, refit_factor=1.2, **kw)
    again.fit(X, y, eval_set=[(Xv, yv)])
    assert again.best_iteration_ == 0 and np.isfinite(again.predict(Xv)).all()
    line = cox_deviance(np.where(yv.event, yv.time, -yv.time), m.predict(Xv))
    assert m.best_score_ == pytest.approx(line)
    assert np.isfinite(m.predict_survival_function(Xv, [0.5])).all()
    assert "linear start" in m.summary() and "x0" in m.summary()
    assert "best without any tree" in capsys.readouterr().out
    np.testing.assert_array_equal(m.feature_importances_, 0.0)


def test_saved_models_keep_the_start(tmp_path):
    X, y = _frame()
    m = RepLeafSurvival(**COMMON).fit(X, y)
    m.save_model(tmp_path / "m")
    again = RepLeafSurvival.load_model(tmp_path / "m")
    X.loc[0, "level"], X.loc[1, "x0"] = "new", np.nan
    np.testing.assert_allclose(again.predict(X), m.predict(X), rtol=1e-12)
    curves, saved = (k.predict_survival_function(X, [0.3]) for k in (m, again))
    np.testing.assert_allclose(saved, curves)


def test_refit_starts_from_a_line_through_all_rows():
    (X, y), (Xv, yv) = _frame(), _frame(150, 1)
    kw = {**COMMON, "early_stopping_rounds": 5}
    m = RepLeafSurvival(refit_factor=1.2, **kw).fit(X, y, eval_set=[(Xv, yv)])
    whole = RepLeafSurvival(**{**COMMON, "n_estimators": m.best_iteration_})
    whole.fit(pd.concat([X, Xv]), pd.concat([y, yv]))
    np.testing.assert_allclose(m.predict(Xv), whole.predict(Xv))


def test_the_baseline_uses_the_scores_the_trees_saw():
    """Expected and observed events agree on the training rows, up to what the trees fitted."""
    X, y = _frame(2000, 7)
    m = RepLeafSurvival(**{**COMMON, "n_estimators": 1}).fit(X, y)
    Xt, yt = _frame(4000, 8)
    hazard = m.predict_cumulative_hazard_function(Xt, np.minimum(yt.time, m.last_time_))
    assert np.diag(hazard).sum() == pytest.approx(yt.event.sum(), rel=0.1)


def test_linear_start_is_a_parameter_of_this_estimator_only():
    assert clone(RepLeafSurvival(linear_start=False)).get_params()["linear_start"] is False
    assert "linear_start" not in RepLeafRegressor().get_params()
    X, y = _frame()
    with pytest.raises(ValueError, match="linear_start"):
        RepLeafSurvival(linear_start="yes").fit(X, y)


def test_the_start_is_the_same_for_every_run_and_does_not_touch_the_callers_dataset():
    X, y = _frame()
    ds = RepLeafDataset(X, y=np.where(y.event, y.time, -y.time))
    before = ds.y.copy()
    a, b = (RepLeafSurvival(**COMMON).fit(ds).predict(X) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ds.y, before)


def test_a_model_without_trees_is_the_line():
    X, y, _ = _linear_world()
    m = RepLeafSurvival(n_estimators=0).fit(X, y)
    np.testing.assert_allclose(m.predict(X), m.linear_start_.predict(X))
    assert np.isfinite(m.predict_survival_function(X[:3], [0.2])).all()
