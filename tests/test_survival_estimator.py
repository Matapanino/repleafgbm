"""RepLeafSurvival: targets, training, curves, saving."""

from __future__ import annotations

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from repleafgbm import RepLeafDataset, RepLeafRegressor, RepLeafSurvival, survival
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


def test_linear_leaves_are_refused():
    """Where next to no events were expected, the slope of such a leaf has no bound."""
    X, event, time = _table(100)
    with pytest.raises(ValueError, match="constant leaves only"):
        _model(leaf_model="embedded_linear").fit(X, _structured(event, time))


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
    with pytest.raises(TypeError, match="objective"):
        _model(objective="squared_error")


def test_scores_far_from_zero_give_finite_curves():
    X, event, time = _table(200)
    model = _model(l2_leaf=0.0, min_samples_leaf=1, n_estimators=400, learning_rate=0.5)
    model.fit(X, np.where(event, time, -time))
    h = model.predict_cumulative_hazard_function(X)
    assert np.isfinite(h).all() and np.isfinite(model.predict(X)).all()


def test_rows_that_all_die_first_do_not_stop_the_learning_of_the_others():
    """Such rows have next to no Hessian, so an unshrunken leaf would move by hundreds."""
    rng = np.random.default_rng(0)
    n = 40_000
    X = pd.DataFrame({"first": np.arange(n) < 40, "b": rng.integers(0, 2, n)}).astype(float)
    time = 2 + rng.exponential(size=n) * np.exp(-X.b.to_numpy())
    time[:40] = 1.0
    X.loc[X["first"] == 1, "b"] = 0.0
    model = RepLeafSurvival(num_leaves=4, n_estimators=40).fit(X, time)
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


def test_a_fit_that_fails_leaves_the_earlier_model_whole():
    X, event, time = _table(200)
    y = np.where(event, time, -time)
    model = _model().fit(X, y)
    raw, curves = model.predict(X), model.predict_survival_function(X)
    with pytest.raises(ValueError, match="event"):
        model.fit(X[["b", "a"]], y, sample_weight=1.0 - event)  # all events have weight 0
    np.testing.assert_array_equal(model.predict(X), raw)
    np.testing.assert_array_equal(model.predict_survival_function(X), curves)


def test_concordance_goes_by_position():
    y = pd.Series([1.0, 2.0, -3.0], index=[2, 1, 0])
    assert concordance_index(y, pd.Series([0.0, 2.0, 1.0])) == pytest.approx(1 / 3)


def _folds(**kw):
    return _model(**{"n_folds": 4, "early_stopping_rounds": 5, "random_state": 7, **kw})


@pytest.mark.parametrize("weighted", [False, True])
def test_the_mean_of_the_fold_models_is_that_of_a_loop_written_by_hand(weighted):
    X, event, time = _table(303)
    y = np.where(event, time, -time)
    w = np.random.default_rng(1).choice([0.0, 1.0, 2.5], 303) if weighted else None
    model = _folds().fit(X, y, sample_weight=w)

    rng, part = np.random.default_rng([7, 4]), np.empty(303, int)
    counts = event if w is None else event & (w > 0)
    for rows in (np.flatnonzero(counts), np.flatnonzero(~counts)):
        part[rng.permutation(rows)] = np.arange(len(rows)) % 4
    Xt = _table(50, seed=1)[0]
    new, own, rounds = [], np.empty(303), []
    for k in range(4):
        a, b = part != k, part == k
        one = _model(early_stopping_rounds=5, random_state=7)
        if w is None:
            one.fit(X[a], y[a], eval_set=[(X[b], y[b])])
        else:
            learn = RepLeafDataset(X[a], y[a], sample_weight=w[a])
            held = RepLeafDataset(X[b], y[b], sample_weight=w[b], metadata=learn.metadata)
            one.fit(learn, eval_set=[held])
        level = np.average(one.predict(X), weights=w)
        own[b] = one.predict(X[b]) - level
        new.append(one.predict(Xt) - level)
        rounds.append(one.best_iteration_)
    np.testing.assert_allclose(model.predict(Xt), np.mean(new, axis=0), rtol=0, atol=1e-12)
    times, log_base = log_baseline_hazard(y, own, w)
    np.testing.assert_array_equal(model.event_times_, times)
    np.testing.assert_allclose(model.log_baseline_cumulative_hazard_, log_base, atol=1e-12)
    assert model.last_time_ == time[slice(None) if w is None else w > 0].max()
    assert [m.best_iteration_ for m in model.fold_models_] == rounds and len(set(rounds)) > 1
    assert model.best_iteration_ == round(np.mean(rounds))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"n_folds": 1}, "at least 2"),
        ({"n_folds": True}, "at least 2"),
        ({"n_folds": 4.0}, "at least 2"),
        ({"early_stopping_rounds": None}, "needs early_stopping_rounds"),
        ({"refit_factor": 1.0}, "refit_factor=None"),
        ({"n_folds": 20}, "lower n_folds"),
    ],
)
def test_folds_say_what_they_need(change, message):
    X, event, time = _table(30)
    assert 4 < event.sum() < 20
    with pytest.raises(ValueError, match=message):
        _folds(**change).fit(X, _structured(event, time))


def test_copies_of_a_row_share_a_part(monkeypatch):
    X, event, time = _table(120)
    rows = np.random.default_rng(3).choice(120, 300)  # a bootstrap sample
    held, part = [], survival._part

    def spy(dataset, weight, which):
        held.append(which)
        return part(dataset, weight, which)

    monkeypatch.setattr(survival, "_part", spy)
    _folds().fit(X.iloc[rows], _structured(event[rows], time[rows]))
    of_row = np.argmax(held[::2], axis=0)
    for row in np.unique(rows):
        assert len(set(of_row[rows == row])) == 1
    assert (np.bincount(of_row[event[rows]], minlength=4) > 0).all()

    held.clear()  # older records of the same people, switched off by their weight, change nothing
    twice = np.r_[rows, rows]
    y = _structured(event[twice], time[twice] + np.repeat([0, 1], 300))
    _folds().fit(X.iloc[twice], y, sample_weight=np.repeat([1.0, 0.0], 300))
    of_row = np.argmax(held[::2], axis=0)[:300]
    for row in np.unique(rows):
        assert len(set(of_row[rows == row])) == 1

    few = np.r_[np.repeat(np.flatnonzero(event)[:3], 10), np.flatnonzero(~event)]
    with pytest.raises(ValueError, match="only 3 different rows"):
        _folds().fit(X.iloc[few], _structured(event[few], time[few]))


def test_people_who_look_alike_are_not_copies(monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"treated": rng.integers(0, 2, 600), "stage": rng.integers(1, 3, 600)})
    time = np.ceil(rng.exponential(np.where(X.treated, 6, 3)))
    event, time = time <= 4, np.minimum(time, 4)
    held, part = [], survival._part

    def spy(dataset, weight, which):
        held.append(which)
        return part(dataset, weight, which)

    monkeypatch.setattr(survival, "_part", spy)
    _folds(n_folds=10).fit(X, _structured(event, time))  # more parts than different rows per level
    of_row = np.argmax(held[::2], axis=0)
    sizes = [np.bincount(of_row[rows], minlength=10) for rows in (event, ~event)]
    assert all(np.ptp(size) <= 1 for size in sizes)


def test_folds_take_no_eval_set_and_count_events_that_have_weight():
    X, event, time = _table(80)
    y = _structured(event, time)
    with pytest.raises(ValueError, match="add the rows of eval_set"):
        _folds().fit(X, y, eval_set=[(X, y)])
    weight = np.ones(80)
    weight[np.flatnonzero(event)[3:]] = 0.0
    with pytest.raises(ValueError, match="only 3"):
        _folds().fit(X, y, sample_weight=weight)
    assert np.isfinite(_folds(n_folds=3).fit(X, y, sample_weight=weight).predict(X)).all()


def test_a_table_as_target_of_a_dataset_is_told_the_way_out():
    X, event, time = _table(30)
    with pytest.raises(ValueError, match="encode_survival_target"):
        RepLeafDataset(X, pd.DataFrame({"event": event, "time": time}))


def test_folds_take_every_form_of_the_data():
    X, event, time = _table(200)
    signed, weight = np.where(event, time, -time), np.r_[np.ones(100), np.full(100, 2.0)]
    want = _folds().fit(X, signed).predict(X)
    frame = pd.DataFrame({"time": time, "event": event})
    shuffled = X.set_index(np.arange(200)[::-1])  # rows go by position
    for data in (
        (X, _structured(event, time)),
        (shuffled, frame),
        (X, pd.Series(signed)),
        (RepLeafDataset(X, signed),),
    ):
        np.testing.assert_array_equal(_folds().fit(*data).predict(X), want)
    numbers = X[["a", "b"]]
    a, b = (_folds().fit(v, frame).predict(v) for v in (numbers, numbers.to_numpy()))
    np.testing.assert_array_equal(a, b)
    with_weights = RepLeafDataset(X, signed, sample_weight=weight)
    a = _folds().fit(X, signed, sample_weight=weight).predict(X)
    np.testing.assert_array_equal(_folds().fit(with_weights).predict(X), a)
    assert (a != want).any()
    assert with_weights.n_rows == 200 and with_weights.start is None


def test_the_parts_of_a_good_target_are_not_questioned():
    """A part may lack censored rows, or hold only times of 1, where all rows together are fine."""
    X, event, time = _table(80)
    one_censored = np.where(np.arange(80) == 0, -time, time)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _folds().fit(X, pd.DataFrame({"event": np.ones(80, bool), "time": time}))
        _folds().fit(X, pd.DataFrame({"event": event, "time": np.ones(80)}))
        _folds().fit(RepLeafDataset(X, one_censored))
    with pytest.warns(UserWarning, match="no row") as seen:
        _folds().fit(X, time)
    assert len(seen) == 1 and seen[0].filename == __file__


def test_a_refit_does_not_question_a_good_target():
    X, _, time = _table(120)
    for event, t in ((np.ones(120, bool), time), (time > 1, np.ones(120))):
        y = pd.DataFrame({"event": event, "time": t})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = _model(early_stopping_rounds=5, refit_factor=1.0)
            model.fit(X[:90], y[:90], eval_set=[(X[90:], y[90:])])
        assert np.isfinite(model.predict(X)).all()


def test_folds_take_a_generator():
    X, event, time = _table(120)
    y = _structured(event, time)
    kw = dict(n_folds=3, early_stopping_rounds=5)
    a, b = (
        _model(random_state=np.random.default_rng(3), **kw).fit(X, y).predict(X) for _ in range(2)
    )
    np.testing.assert_array_equal(a, b)


def test_too_few_events_for_the_concordance_index_name_the_way_out():
    X = np.arange(12.0)[:, None]
    y = np.r_[np.full(10, -1.0), 2.0, 3.0]
    with pytest.raises(ValueError, match="comparable pair.*cox_deviance"):
        _model(n_folds=2, early_stopping_rounds=5, eval_metric="concordance").fit(X, y)


def test_score_limits_metric_advice_to_early_stopping():
    X, event, time = _table(80)
    model = _model(n_estimators=2).fit(X, _structured(event, time))
    with pytest.raises(ValueError, match="comparable pair.*[Ee]arly stopping.*eval_metric"):
        model.score(X[:3], [-1.0, -2.0, 3.0])


@pytest.mark.parametrize("n_folds", [None, 2])
def test_saving_a_generator_names_the_parameter_and_an_alternative(tmp_path, n_folds):
    X, event, time = _table(80)
    model = _model(
        random_state=np.random.default_rng(3),
        n_folds=n_folds,
        early_stopping_rounds=n_folds and 5,
        n_estimators=2,
    ).fit(X, _structured(event, time))
    with pytest.raises(TypeError, match="random_state.*integer"):
        model.save_model(tmp_path / "m")
    assert not (tmp_path / "m").exists()


def test_missing_follow_up_in_a_fold_names_the_file(tmp_path):
    X, event, time = _table(80)
    model = _folds(n_folds=2, n_estimators=2).fit(X, _structured(event, time))
    model.save_model(tmp_path / "m")
    file = tmp_path / "m" / "fold_0" / "model_config.json"
    saved = json.loads(file.read_text())
    del saved["config"]["last_time_"]
    file.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="fold_0.*model_config.json.*last_time_"):
        RepLeafSurvival.load_model(tmp_path / "m")


@pytest.mark.parametrize("key", ["config", "n_fold_models", "fold_level", "event_times_"])
def test_a_damaged_directory_of_fold_models_names_the_file(tmp_path, key):
    X, event, time = _table(120)
    y = _structured(event, time)
    _model(n_folds=2, early_stopping_rounds=5).fit(X, y).save_model(tmp_path / "m")
    file = tmp_path / "m" / "model_config.json"
    saved = json.loads(file.read_text())
    del (saved if key in saved else saved["config"])[key]
    file.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match=f"model_config.json.*{key}"):
        RepLeafSurvival.load_model(tmp_path / "m")


def test_other_estimators_say_whose_the_fold_models_are(tmp_path):
    X, event, time = _table(120)
    y = _structured(event, time)
    _model(n_folds=2, early_stopping_rounds=5).fit(X, y).save_model(tmp_path / "m")
    with pytest.raises(ValueError, match="RepLeafSurvival"):
        RepLeafRegressor.load_model(tmp_path / "m")


def test_what_a_mean_of_fold_models_says_about_itself():
    X, event, time = _table(400)
    y = _structured(event, time)
    model = _folds().fit(X, y)
    models = model.fold_models_
    assert len(models) == 4 and all(type(m) is RepLeafSurvival for m in models)
    for kind in ("gain", "split"):
        want = np.mean([m.get_feature_importance(kind) for m in models], axis=0)
        np.testing.assert_allclose(model.get_feature_importance(kind), want)
    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert model.best_score_ == pytest.approx(np.mean([m.best_score_ for m in models]))
    assert list(model.evals_result_) == ["fold_0", "fold_1", "fold_2", "fold_3"]
    assert model.evals_result_["fold_2"] == models[2].evals_result_["valid_0"]
    assert "mean of 4 models" in model.summary() and model.summary().count("linear start") == 4
    for name in ("booster_", "linear_start_", "phase_seconds_"):
        with pytest.raises(AttributeError, match=f"4 models.*fold_models_.*{name}"):
            getattr(model, name)
    assert list(model.feature_names_in_) == ["a", "b", "g"] == list(model.routing_feature_names_)
    assert model.n_features_in_ == 3 and model.encoder_ is None
    assert model.score(X, y) == concordance_index(np.where(event, time, -time), model.predict(X))
    curves = model.predict_survival_function(X[:9])
    assert curves.shape == (9, len(np.unique(time[event])))
    assert (np.diff(curves, axis=1) <= 0).all() and (curves > 0).all()
    with pytest.raises(AttributeError, match="no attribute 'booster_'"):
        _folds().booster_
    assert _folds().fold_models_ is None and _folds().best_iteration_ is None
    assert _model().fit(X, y).fold_models_ is None


def test_a_dataset_with_the_metadata_of_the_model_is_read_by_all_fold_models():
    """Also if a level is missing where some of them learned."""
    X, event, time = _table(200)
    X.loc[17, "g"] = "rare"
    model = _folds().fit(X, _structured(event, time))
    data = RepLeafDataset(X, metadata=model.metadata_)
    np.testing.assert_array_equal(model.predict(data), model.predict(X))
    with pytest.raises(ValueError, match="metadata"):
        model.predict(RepLeafDataset(X[["b", "a", "g"]]))


def test_saved_fold_models_are_the_same_model(tmp_path):
    X, event, time = _table(300)
    model = _folds().fit(X, _structured(event, time))
    want, curves = model.predict(X), model.predict_survival_function(X)
    _model().fit(X, _structured(event, time)).save_model(tmp_path / "m")
    model.save_model(tmp_path / "m")  # nothing of the earlier model is left
    names = {p.name for p in (tmp_path / "m").iterdir()}
    folds = {f"fold_{k}" for k in range(4)}
    assert names == folds | {"model_config.json", "summary.txt"}
    assert [p.name for p in tmp_path.iterdir()] == ["m"]
    loaded = RepLeafSurvival.load_model(tmp_path / "m")
    loaded.set_params(n_folds=3).save_model(tmp_path / "again")  # what was fitted counts
    for other in (loaded, RepLeafSurvival.load_model(tmp_path / "again")):
        np.testing.assert_array_equal(other.predict(X), want)
        np.testing.assert_array_equal(other.predict_survival_function(X), curves)
        assert other.best_iteration_ == model.best_iteration_
        assert other.best_score_ == model.best_score_ and other.summary() == model.summary()
        np.testing.assert_array_equal(other.feature_importances_, model.feature_importances_)
        with pytest.raises(AttributeError, match="4 models"):
            other.linear_start_
    assert loaded.set_params(n_folds=4).get_params() == model.get_params()
    for part in (tmp_path / "m" / "fold_3").iterdir():
        part.unlink()
    with pytest.raises(FileNotFoundError, match="fold_3"):
        RepLeafSurvival.load_model(tmp_path / "m")
    with pytest.raises(ValueError, match="format version"):
        RepLeafRegressor.load_model(tmp_path / "m")


def test_a_model_without_folds_is_saved_as_before_they_existed(tmp_path):
    X, event, time = _table(100)
    model = _model(n_estimators=2).fit(X, _structured(event, time))
    model.save_model(tmp_path / "m")
    saved = json.loads((tmp_path / "m" / "model_config.json").read_text())
    assert saved["format_version"] == 3
    assert not [k for k in saved["config"] if "fold" in k]
    assert RepLeafSurvival.load_model(tmp_path / "m").get_params() == model.get_params()


def test_folds_are_an_ordinary_parameter():
    X, event, time = _table(150)
    y = _structured(event, time)
    assert RepLeafSurvival().get_params()["n_folds"] is None
    model = _folds(n_estimators=5).fit(X, y)
    again = clone(model)
    assert again.get_params() == model.get_params() and again.fold_models_ is None
    np.testing.assert_array_equal(again.fit(X, y).predict(X), model.predict(X))
    copied = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(copied.predict(X), model.predict(X))
    np.testing.assert_array_equal(
        copied.predict_survival_function(X), model.predict_survival_function(X)
    )
    assert np.isfinite(_folds(n_estimators=5, random_state=None).fit(X, y).predict(X)).all()


@pytest.mark.parametrize("first", [None, 4])
def test_a_fold_fit_that_is_interrupted_leaves_the_earlier_model_whole(first, monkeypatch):
    X, event, time = _table(150)
    y = _structured(event, time)
    model = _folds(n_folds=first, early_stopping_rounds=first and 5).fit(X, y)
    before = dict(vars(model))
    raw, curves = model.predict(X), model.predict_survival_function(X)
    model.set_params(n_folds=3, early_stopping_rounds=5)
    calls, one_fit = [], RepLeafSurvival._after_boosting

    def interrupted(self, dataset):
        calls.append(self)
        if len(calls) == 2:
            raise KeyboardInterrupt
        one_fit(self, dataset)

    monkeypatch.setattr(RepLeafSurvival, "_after_boosting", interrupted)
    with pytest.raises(KeyboardInterrupt):
        model.fit(X[["b", "a"]], y)
    assert len(calls) == 2
    model.set_params(n_folds=first, early_stopping_rounds=first and 5)
    assert vars(model) == before
    np.testing.assert_array_equal(model.predict(X), raw)
    np.testing.assert_array_equal(model.predict_survival_function(X), curves)


def test_a_new_fit_keeps_nothing_of_the_other_kind():
    X, event, time = _table(150)
    y = _structured(event, time)
    model = _folds().fit(X, y)
    model.set_params(n_folds=None, early_stopping_rounds=None).fit(X, y)
    plain = _model(random_state=7).fit(X, y)
    assert vars(model).keys() == vars(plain).keys() and model.fold_models_ is None
    np.testing.assert_array_equal(model.predict(X), plain.predict(X))
    model.set_params(n_folds=4, early_stopping_rounds=5).fit(X, y)
    folds = _folds().fit(X, y)
    assert vars(model).keys() == vars(folds).keys() and not hasattr(model, "booster_")
    np.testing.assert_array_equal(model.predict(X), folds.predict(X))


def test_fold_models_without_trees_are_a_mean_of_lines():
    X, event, time = _table(150)
    model = _folds(n_estimators=0).fit(X, _structured(event, time))
    assert model.best_iteration_ == 0 and not model.feature_importances_.any()
    lines = [m.predict(X) - m.predict(X).mean() for m in model.fold_models_]
    np.testing.assert_allclose(model.predict(X), np.mean(lines, axis=0), atol=1e-12)
    # With no start and no tree there is nothing that early stopping could choose.
    model = _folds(n_estimators=0, linear_start=False).fit(X, _structured(event, time))
    assert model.best_iteration_ is None and not model.predict(X).any()
