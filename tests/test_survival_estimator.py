"""RepLeafSurvival: targets, training, curves, saving."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafDataset, RepLeafRegressor, RepLeafSurvival
from repleafgbm.core.metrics import make_metric
from repleafgbm.core.survival import log_baseline_hazard
from repleafgbm.survival import concordance_index, encode_survival_target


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
    """Breslow's identity on the training rows. It is exact only without ties, and for the
    scores the trees saw: a linear start gives training rows those of a model blind to them."""
    X, event, time = _table()
    time = time + np.random.default_rng(1).random(len(time))
    model = _model(linear_start=False).fit(X, _structured(event, time))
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
    model = _model(
        eval_metric="concordance", early_stopping_rounds=10, n_estimators=200, linear_start=False
    )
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


@pytest.mark.parametrize("leaf_model", ["constant", "embedded_linear", "adaptive"])
def test_rows_that_all_die_first_do_not_stop_the_learning_of_the_others(leaf_model):
    """Such rows have next to no Hessian, so an unshrunken leaf would move by hundreds."""
    rng = np.random.default_rng(0)
    n = 40_000
    X = pd.DataFrame({"first": np.arange(n) < 40, "b": rng.integers(0, 2, n)}).astype(float)
    time = 2 + rng.exponential(size=n) * np.exp(-X.b.to_numpy())
    time[:40] = 1.0
    X.loc[X["first"] == 1, "b"] = 0.0
    model = RepLeafSurvival(leaf_model=leaf_model, num_leaves=4, n_estimators=40).fit(X, time)
    raw = model.predict(pd.DataFrame({"first": [0.0, 0.0, 1.0], "b": [0.0, 1.0, 0.0]}))
    assert raw[1] - raw[0] == pytest.approx(1.0, abs=0.15)
    assert raw[2] - raw[0] < 30


def test_time_and_event_as_two_arguments_are_refused():
    X, event, time = _table(80)
    with pytest.raises(TypeError):
        _model().fit(X, time, event)
    model = _model().fit(X, np.where(event, time, -time))
    with pytest.raises(TypeError):
        model.score(X, time, event)
    with pytest.warns(UserWarning, match="no row"):
        _model().fit(RepLeafDataset(X, time, event.astype(float)))


def test_kinds_of_columns_people_have():
    X, event, time = _table(80)
    want = _model().fit(X, np.where(event, time, -time)).predict(X)
    for flag in (pd.array(event, dtype="boolean"), event.astype(object)):
        y = pd.DataFrame({"event": flag, "days": pd.array(time.astype(int), dtype="Int64")})
        np.testing.assert_array_equal(_model().fit(X, y).predict(X), want)
    gaps = event.astype(object)
    gaps[3] = None
    waited = pd.to_timedelta(time, unit="D")
    for y, message in (
        (pd.DataFrame({"event": pd.array(gaps, dtype="boolean"), "days": time}), "missing"),
        (pd.DataFrame({"event": event, "days": waited}), "number"),
        (pd.Series(waited), "number"),
        (pd.DataFrame({"censored": ~event, "days": time}), "censored"),
        (pd.DataFrame({"event": event, "days": time, "id": 1}), "id"),
        (np.where(event, 1, -1), "flags"),
    ):
        with pytest.raises(ValueError, match=message):
            _model().fit(X, y)
    with pytest.raises(ValueError, match="flags"):
        _model().fit(RepLeafDataset(X, np.where(event, 1, -1)))
    with pytest.raises(ValueError, match="signed"):
        _model().fit(RepLeafDataset(X, _structured(event, time)))
    with pytest.raises(ValueError, match="length|rows"):
        _model().fit(X, _structured(event, time)).score(X, _structured(event, time)[1:])


def test_metrics_must_fit_the_target():
    X, event, time = _table(80)
    y = np.where(event, time, -time)
    with pytest.raises(ValueError, match="rmse"):
        _model(eval_metric="rmse").fit(X, y, eval_set=[(X, y)])
    with pytest.raises(ValueError, match="concordance"):
        RepLeafRegressor(eval_metric="concordance").fit(X, time, eval_set=[(X, time)])
    own = make_metric(lambda a, b: float(np.mean(b)), "own")
    assert "own" in _model(eval_metric=own).fit(X, y, eval_set=[(X, y)]).evals_result_["valid_0"]


@pytest.mark.parametrize("metric", ["cox_deviance", "concordance"])
def test_weights_of_an_evaluation_set_count(metric):
    X, event, time = _table(300)
    y, weight = np.where(event, time, -time), np.r_[np.ones(60), np.zeros(40)]
    train = RepLeafDataset(X[:200], y[:200])
    held = RepLeafDataset(X[200:], y[200:], sample_weight=weight)
    fewer = RepLeafDataset(X[200:260], y[200:260])
    a, b = (
        _model(eval_metric=metric).fit(train, eval_set=[e]).evals_result_["valid_0"][metric]
        for e in (held, fewer)
    )
    np.testing.assert_allclose(a, b)


def test_supervised_encoders_see_weights_once():
    X, event, time = _table(200)
    y = np.where(event, time, -time)
    model = _model()
    data = model._prepare_target(RepLeafDataset(X, y), is_train=True)
    plain = model._pretrain_target(data)
    np.testing.assert_allclose(model._pretrain_target(data, np.full(200, 7.0)), plain, atol=1e-12)
    zero = model._pretrain_target(data, np.r_[0.0, np.ones(199)])
    assert zero[0] == 0 and np.isfinite(zero).all()


def test_the_baseline_uses_the_scores_the_training_saw():
    """With target encoding, a training row's own outcome must stay out of its score."""
    X, event, time = _table(400)
    y = np.where(event, time, -time)
    X["key"] = pd.Categorical(np.arange(400) % 100)
    kw = dict(leaf_model="embedded_linear", encoder="target_encoding", min_samples_leaf=20)
    model = _model(**kw).fit(X, y)
    # A second look at the same rows encodes them with their own outcomes.
    again = log_baseline_hazard(y, model.predict(X))[1]
    assert not np.allclose(again, model.log_baseline_cumulative_hazard_)


def test_a_flag_for_censoring_is_never_read_as_an_event():
    X, event, time = _table(60)
    frame = pd.DataFrame({"censored": ~event, "days": time})
    for y in (frame, frame.to_records(index=False), frame.rename(columns={"censored": "is_cens"})):
        with pytest.raises(ValueError, match="cens"):
            _model().fit(X, y)
    # scikit-survival calls the flag of an event "cens" in one of its tables.
    y = frame.assign(censored=event)
    old_name = y.rename(columns={"censored": "cens"}).to_records(index=False)
    want = _model().fit(X, _structured(event, time)).predict(X)
    np.testing.assert_array_equal(_model().fit(X, old_name).predict(X), want)
    lost = y.rename(columns={"censored": "license_lost"})
    np.testing.assert_array_equal(_model().fit(X, lost).predict(X), want)


def test_the_helper_is_safe_where_a_minus_sign_is_not():
    event, time = np.array([True, False]), np.array([5, 8], "uint16")
    np.testing.assert_array_equal(encode_survival_target(event, time), [5, -8])
    with pytest.raises(ValueError, match="True/False"):
        encode_survival_target(np.array([2, 1]), time)  # 2 = event in many tables made with R
    X = np.arange(2.0)[:, None]
    with pytest.raises(ValueError, match="unsigned"):
        _model().fit(X, np.where(event, time, -time))


def test_single_precision_times_mean_what_they_say():
    X, time = np.zeros((40, 1)), np.tile(np.array([0.1, 0.7], "float32"), 20)
    event = np.ones(40, bool)
    frame = pd.DataFrame({"event": event, "time": time})
    for data in ((X, time), (X, frame), (RepLeafDataset(X, time),)):
        model = _model(n_estimators=1).fit(*data)
        s = model.predict_survival_function(X[:1], times=[0.1, 0.7])
        assert 0 < s[0, 1] < s[0, 0] < 1
        np.testing.assert_array_equal(
            model.predict_survival_function(X[:1], np.array([0.1, 0.7], "float32")), s
        )


def test_targets_that_are_right_are_not_refused():
    X, event, time = _table(60)
    one = pd.DataFrame({"event": event, "time": np.ones(60)})
    y = pd.DataFrame({"event": event, "time": time})
    model = _model().fit(X, y, eval_set=[(X, one)])
    assert model.score(X, one) >= 0
    _model().fit(X, one)
    signed = pd.Series(np.where(event, time, -time).astype(int))
    want = _model().fit(X, signed).predict(X)
    np.testing.assert_array_equal(_model().fit(X, signed.astype("Int64")).predict(X), want)


@pytest.mark.parametrize(
    ("y", "message"),
    [
        (None, "target"),
        ({"event": [True], "time": [1.0]}, "one value per row"),
        ([], "no rows"),
        (["yes", "no"], "comparing"),
        (pd.DataFrame({"dead": ["yes", "no"], "time": [1.0, 2.0]}), "comparing"),
        (pd.DataFrame({"dead": [2, 1], "time": [1.0, 2.0]}), "comparing"),
    ],
)
def test_messages_name_the_way_out(y, message):
    X, event, time = _table(60)
    model = _model().fit(X, _structured(event, time))
    n = 2 if y is None or isinstance(y, dict) else len(y)
    with pytest.raises(ValueError, match=message):
        _model().fit(X[:n], y)
    if y is not None:
        with pytest.raises(ValueError, match=message):
            model.score(X[:n], y)


def test_times_without_any_censored_row_are_questioned():
    X, event, time = _table(80)
    wrapped = np.where(event, time.astype("uint16"), -time.astype("uint16"))
    for data in ((X, time), (RepLeafDataset(X, time),), (RepLeafDataset(X, wrapped),)):
        with pytest.warns(UserWarning, match="no row"):
            _model(n_estimators=2).fit(*data)
    y = pd.DataFrame({"event": np.ones(80, bool), "time": time})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _model(n_estimators=2).fit(X, y)  # here it is said that all rows had the event
        few = np.where(event, time, -time)
        held = [(X[event][:20], time[event][:20])]
        _model(n_estimators=2).fit(X, few, eval_set=held)  # chance in a small set


@pytest.mark.parametrize("leaf_model", ["constant", "embedded_linear"])
def test_a_fit_that_fails_leaves_the_earlier_model_whole(leaf_model):
    X, event, time = _table(200)
    y = np.where(event, time, -time)
    model = _model(leaf_model=leaf_model).fit(X, y)
    raw, curves = model.predict(X), model.predict_survival_function(X)
    with pytest.raises(ValueError, match="event"):
        model.fit(X[["b", "a"]], y, sample_weight=1.0 - event)  # all events have weight 0
    np.testing.assert_array_equal(model.predict(X), raw)
    np.testing.assert_array_equal(model.predict_survival_function(X), curves)


def test_concordance_goes_by_position():
    y = pd.Series([1.0, 2.0, -3.0], index=[2, 1, 0])
    assert concordance_index(y, pd.Series([0.0, 2.0, 1.0])) == pytest.approx(1 / 3)
