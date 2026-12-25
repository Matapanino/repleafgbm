"""RepLeafSurvival: targets, training, curves, saving."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafDataset, RepLeafRegressor, RepLeafSurvival
from repleafgbm.core.survival import concordance_index


def _table(n: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    X["g"] = rng.choice(["x", "y", "z"], n)
    risk = 0.9 * X.a + 0.7 * (X.b > 0) + 0.5 * (X.g == "z")
    time = np.ceil(20 * rng.weibull(1.3, n) * np.exp(-risk / 1.3)) + 1
    censored_at = np.ceil(rng.exponential(30, n)) + 1
    return X, time <= censored_at, np.minimum(time, censored_at)


def _structured(event, time):
    y = np.empty(len(time), dtype=[("dead", bool), ("days", float)])
    y["dead"], y["days"] = event, time
    return y


def _model(**kw):
    return RepLeafSurvival(**{"n_estimators": 40, "num_leaves": 8, "leaf_model": "constant", **kw})


def test_it_ranks_new_rows_and_its_curves_fit_them():
    X, event, time = _table(1200)
    y = _structured(event, time)
    model = _model(n_estimators=300, early_stopping_rounds=20)
    model.fit(X[:600], y[:600], eval_set=[(X[600:800], y[600:800])])
    assert 0 < model.best_iteration_ < 300
    assert list(model.evals_result_["valid_0"]) == ["cox_deviance"]
    c = model.score(X[800:], y[800:])
    assert c > 0.65
    assert c == concordance_index(np.where(event, time, -time)[800:], model.predict(X[800:]))
    # Among rows of high and of low risk the curves must agree with the share that survives.
    low = model.predict(X[800:]) < np.median(model.predict(X[800:]))
    curves = model.predict_survival_function(X[800:], times=[5, 10])
    for group in (low, ~low):
        seen = (time[800:] > 5) | event[800:]
        alive = (time[800:] > 5)[group & seen].mean()
        assert curves[group, 0].mean() == pytest.approx(alive, abs=0.08)


def test_all_ways_to_write_the_target_agree():
    X, event, time = _table()
    signed = np.where(event, time, -time)
    frame = pd.DataFrame({"time": time, "event": event})  # the order of columns does not matter
    want = _model().fit(X, signed).predict(X)
    for y in (_structured(event, time), frame, pd.Series(signed, index=X.index[::-1])):
        np.testing.assert_array_equal(_model().fit(X, y).predict(X), want)
    np.testing.assert_array_equal(_model().fit(RepLeafDataset(X, signed)).predict(X), want)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda e, t: np.column_stack([e, t]), "which column"),
        (lambda e, t: e.astype(int), "times"),
        (lambda e, t: np.where(e, 1, -1), "times"),
        (lambda e, t: -t, "event"),
        (lambda e, t: np.where(e, t - t.min(), -t), "non-zero|positive"),
        (lambda e, t: _structured(e, t - t.min()), "positive"),
        (lambda e, t: pd.DataFrame({"event": e.astype(int), "time": t}), "bool"),
    ],
)
def test_targets_that_could_be_misread_are_refused(make, message):
    X, event, time = _table(80)
    with pytest.raises(ValueError, match=message):
        _model().fit(X, make(event, time))
    good = np.where(event, time, -time)
    with pytest.raises(ValueError, match=message):
        _model(early_stopping_rounds=5).fit(X, good, eval_set=[(X, make(event, time))])


def test_curves_fall_from_one_and_stop_where_follow_up_ends():
    X, event, time = _table()
    model = _model().fit(X, _structured(event, time))
    np.testing.assert_array_equal(model.event_times_, np.unique(time[event]))
    s = model.predict_survival_function(X[:7])
    assert s.shape == (7, len(model.event_times_))
    assert (np.diff(s, axis=1) <= 0).all() and (s > 0).all() and (s <= 1).all()
    end = time.max()
    h = model.predict_cumulative_hazard_function(X[:7], times=[0.0, 3.0, end, end + 1])
    assert (h[:, 0] == 0).all() and np.isfinite(h[:, :3]).all() and np.isnan(h[:, 3]).all()
    s = model.predict_survival_function(X[:7], [3.0])
    np.testing.assert_allclose(np.exp(-h[:, 1]), s[:, 0])


def test_expected_events_add_up_to_the_observed_ones():
    """Breslow's identity on the training rows. It is exact only without ties."""
    X, event, time = _table()
    time = time + np.random.default_rng(1).random(len(time))
    model = _model().fit(X, _structured(event, time))
    every = np.sort(time)
    own = model.predict_cumulative_hazard_function(X, every)
    assert own[np.arange(len(X)), np.searchsorted(every, time)].sum() == pytest.approx(event.sum())


def test_saved_models_give_the_same_curves(tmp_path):
    X, event, time = _table()
    model = _model().fit(X, _structured(event, time))
    model.save_model(tmp_path / "m")
    loaded = RepLeafSurvival.load_model(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    np.testing.assert_array_equal(
        loaded.predict_survival_function(X), model.predict_survival_function(X)
    )
    np.testing.assert_array_equal(loaded.event_times_, model.event_times_)
    assert loaded.score(X, _structured(event, time)) == model.score(X, _structured(event, time))


def test_weights_count_rows():
    """A weight acts much like repeating the row (not exactly: a repeated event is a tie)."""
    X, event, time = _table(300)
    y = np.where(event, time, -time)
    heavy = np.where(np.arange(300) < 100, 3.0, 1.0)
    twice = np.r_[np.arange(300), np.arange(100), np.arange(100)]
    kw = dict(min_samples_leaf=1, n_estimators=10, num_leaves=3)
    a = _model(**kw).fit(X, y, sample_weight=heavy).predict(X)
    b = _model(**kw).fit(X.iloc[twice].reset_index(drop=True), y[twice]).predict(X)
    plain = _model(**kw).fit(X, y).predict(X)
    assert np.corrcoef(a, b)[0, 1] > np.corrcoef(plain, b)[0, 1]
    zero = np.where(np.arange(300) < 100, 0.0, 1.0)
    out = _model(**kw).fit(X, y, sample_weight=zero)
    np.testing.assert_array_equal(out.event_times_, np.unique(time[100:][event[100:]]))


def test_the_final_fit_on_all_rows_keeps_its_own_curves():
    X, event, time = _table(600)
    y = np.where(event, time, -time)
    model = _model(n_estimators=100, early_stopping_rounds=10, refit_factor=1.2)
    model.fit(X[:400], y[:400], eval_set=[(X[400:], y[400:])])
    np.testing.assert_array_equal(model.event_times_, np.unique(time[event]))


@pytest.mark.parametrize("leaf_model", ["embedded_linear", "adaptive"])
def test_linear_leaves_learn_a_straight_effect(leaf_model):
    X, event, time = _table(900)
    y = _structured(event, time)
    model = _model(leaf_model=leaf_model).fit(X[:600], y[:600])
    assert np.isfinite(model.predict(X)).all() and model.score(X[600:], y[600:]) > 0.65


def test_concordance_can_stop_the_training():
    X, event, time = _table(600)
    y = _structured(event, time)
    model = _model(eval_metric="concordance", early_stopping_rounds=10, n_estimators=200)
    model.fit(X[:400], y[:400], eval_set=[(X[400:], y[400:])])
    history = model.evals_result_["valid_0"]["concordance"]
    assert model.best_score_ == max(history) == pytest.approx(model.score(X[400:], y[400:]))


def test_other_estimators_point_to_this_one():
    X, event, time = _table(60)
    with pytest.raises(ValueError, match="RepLeafSurvival"):
        RepLeafRegressor(objective="cox").fit(X, np.where(event, time, -time))
    with pytest.raises(ValueError, match="squared_error"):
        _model(objective="squared_error").fit(X, np.where(event, time, -time))


def test_scores_far_from_zero_give_finite_curves():
    X, event, time = _table(200)
    model = _model(l2_leaf=0.0, min_samples_leaf=1, n_estimators=400, learning_rate=0.5)
    model.fit(X, np.where(event, time, -time))
    h = model.predict_cumulative_hazard_function(X)
    assert np.isfinite(h).all() and np.isfinite(model.predict(X)).all()
