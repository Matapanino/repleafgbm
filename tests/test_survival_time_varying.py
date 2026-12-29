"""RepLeafSurvival(time_varying=True): the hazard h0(t) exp(F(x) + a(t) G(x))."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from repleafgbm import RepLeafDataset, RepLeafSurvival
from repleafgbm.core import time_varying
from repleafgbm.core.leaf_models import ConstantLeafModel
from repleafgbm.core.metrics import make_metric
from repleafgbm.core.survival import CoxPH, cox_deviance, log_baseline_hazard
from repleafgbm.core.time_varying import TimeBlocks, TimeVaryingCox, TimeVaryingDeviance
from repleafgbm.survival import concordance_index


def _rows(seed: int, n: int = 60, ties: bool = True):
    """Signed times, two scores per row, and weights of which some are 0."""
    rng = np.random.default_rng(seed)
    time = rng.integers(1, 25, n).astype(float) if ties else rng.permutation(n) + 1.0
    y = np.where(rng.random(n) < 0.7, time, -time)
    w = rng.uniform(0.2, 3.0, n)
    w[[4, 9, 30]] = 0.0
    return y, rng.normal(size=(n, 2)), w


def _loss(y, raw, w, blocks):
    """The definition: Cox's loss (Efron) of every block, in which the other events are censored."""
    time, loss = np.abs(y), 0.0
    for t in np.unique(time[(y > 0) & (w > 0)]):
        a = blocks.value[max(np.flatnonzero(blocks.start <= t), default=0)]
        score = raw[:, 0] + a * raw[:, 1]
        tied = (y == t) & (w > 0)
        d = tied.sum()
        risk, own = (w * np.exp(score))[time >= t].sum(), (w * np.exp(score))[tied].sum()
        loss -= (w * score)[tied].sum()
        loss += sum(w[tied].mean() * np.log(risk - k / d * own) for k in range(d))
    return loss


def _reversing(n: int = 1200, seed: int = 0):
    """``a`` raises the hazard until time 1 and lowers it afterwards; ``b`` acts all the time."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.choice([-1.0, 1.0], n), "b": rng.normal(size=n)})
    X["c"] = rng.normal(size=n)
    early, late = (np.exp(s * 1.2 * X.a + 0.5 * X.b).to_numpy() for s in (1, -1))
    hazard = rng.exponential(size=n)
    time = np.where(hazard < early, hazard / early, 1 + (hazard - early) / late) + 1e-3
    left = rng.exponential(4.0, n) + 1e-3
    y = pd.DataFrame({"event": time <= left, "time": np.minimum(time, left)})

    def alive(rows, t):
        return np.exp(-(early[rows] * min(t, 1.0) + late[rows] * max(t - 1.0, 0.0)))

    return X, y, alive


def _table(n: int = 300, seed: int = 0):
    """Ties, a category, and missing values."""
    X, y, _ = _reversing(n, seed)
    rng = np.random.default_rng(seed + 100)
    X["g"] = rng.choice(["x", "y", "z"], n)
    X.loc[rng.random(n) < 0.1, "b"] = np.nan
    return X, y.assign(time=np.ceil(10 * y.time))


def _signed(y):
    return np.where(y.event, y.time, -y.time)


def _model(**kw):
    return RepLeafSurvival(**{"n_estimators": 40, "time_varying": True, **kw})


def _folds(**kw):
    return _model(**{"n_folds": 4, "early_stopping_rounds": 5, "random_state": 7, **kw})


# ---------------------------------------------------------------------- #
# The loss
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("ties", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_the_gradient_is_that_of_the_loss_and_the_hessian_bounds_it(ties, weighted):
    y, raw, w = _rows(3, ties=ties)
    given = w if weighted else None
    w = w if weighted else np.ones(len(y))
    blocks = TimeBlocks(y, given)
    grad, hess = TimeVaryingCox(blocks).weighted_grad_hess(y, raw, given)
    now, eps = _loss(y, raw, w, blocks), 1e-4
    for i in range(len(y)):
        for k in range(2):
            up, down = raw.copy(), raw.copy()
            up[i, k] += eps
            down[i, k] -= eps
            high, low = _loss(y, up, w, blocks), _loss(y, down, w, blocks)
            assert grad[i, k] == pytest.approx((high - low) / (2 * eps), abs=1e-6)
            assert hess[i, k] >= (high - 2 * now + low) / eps**2 - 1e-4
    assert (hess > 0).all()
    events = w[y > 0].sum()
    assert TimeVaryingDeviance(blocks)(y, raw, given) == pytest.approx(now / events, rel=1e-12)


@pytest.mark.parametrize("weighted", [True, False])
def test_it_is_the_sum_of_ordinary_cox_losses(weighted):
    """That of a block has the score F + a G, and the events of all other blocks are censored."""
    y, raw, w = _rows(6)
    w = w if weighted else None
    blocks = TimeBlocks(y, w)
    block = np.maximum(np.searchsorted(blocks.start, np.abs(y), side="right") - 1, 0)
    grad, hess = np.zeros((2, len(y), 2))
    for b, a in enumerate(blocks.value):
        own = np.where(block == b, y, -np.abs(y))
        g, h = CoxPH().weighted_grad_hess(own, raw @ (1, a), w)
        grad += np.c_[g, a * g]
        hess += np.c_[h, a**2 * h]
    got = TimeVaryingCox(blocks).weighted_grad_hess(y, raw, w)
    np.testing.assert_allclose(got[0], grad, atol=1e-10)
    np.testing.assert_allclose(got[1], hess, atol=1e-10)


@pytest.mark.parametrize("weighted", [True, False])
def test_without_a_second_score_it_is_the_cox_model(weighted):
    y, raw, w = _rows(5)
    w = w if weighted else None
    raw[:, 1] = 0.0
    blocks = TimeBlocks(y, w)
    got = TimeVaryingCox(blocks).weighted_grad_hess(y, raw, w)
    for two, one in zip(got, CoxPH().weighted_grad_hess(y, raw[:, 0], w)):
        np.testing.assert_allclose(two[:, 0], one, atol=1e-11)
    one = cox_deviance(y, raw[:, 0], w)
    assert TimeVaryingDeviance(blocks)(y, raw, w) == pytest.approx(one, rel=1e-13)
    times, log_hazard = log_baseline_hazard(y, raw[:, 0], w)
    np.testing.assert_array_equal(blocks.fit_baseline(y, raw, w), times)
    upto = np.arange(len(times) + 1)
    hazard = np.exp(np.r_[-np.inf, log_hazard] + raw[:, :1])
    np.testing.assert_allclose(blocks.cumulative_hazard(raw, upto), hazard, rtol=1e-12)
    np.testing.assert_allclose(blocks.single_score(raw), raw[:, 0], atol=1e-12)


def test_a_weight_counts_rows():
    """Exact for censored rows only: an event that is repeated is a tie."""
    y, raw, w = _rows(7)
    w[:] = 1.0
    again = np.flatnonzero(y < 0)
    w[again] = 2.0
    blocks = TimeBlocks(y, w)
    grad, hess = TimeVaryingCox(blocks).weighted_grad_hess(y, raw, w)
    twice = np.r_[np.arange(len(y)), again]
    g, h = TimeVaryingCox(blocks).weighted_grad_hess(y[twice], raw[twice], None)
    for whole, parts in ((grad, g), (hess, h)):
        summed = parts[: len(y)].copy()
        summed[again] += parts[len(y) :]
        np.testing.assert_allclose(whole, summed, atol=1e-10)
    # The blocks count events the same way, and the unit of the weights does not matter.
    both = np.r_[y, y]
    for a, b in (
        (TimeBlocks(y, np.where(y > 10, 2.0, 1.0)), TimeBlocks(np.r_[y, y[y > 10]], None)),
        (TimeBlocks(y, None), TimeBlocks(both, None)),
        (TimeBlocks(y, None), TimeBlocks(y, np.full(len(y), 8.0))),
    ):
        np.testing.assert_array_equal(a.start, b.start)
        np.testing.assert_array_equal(a.value, b.value)


def test_the_blocks_hold_equal_numbers_of_events():
    rng = np.random.default_rng(0)
    y = rng.permutation(320) + 1.0
    y[:160] *= -1
    blocks = TimeBlocks(y, None)
    events = np.sort(y[y > 0])
    np.testing.assert_array_equal(blocks.start, events[::10])
    assert blocks.value.mean() == pytest.approx(0.0, abs=1e-12)
    assert (np.diff(blocks.value) > 0).all() and blocks.value.std() == pytest.approx(0.5, rel=0.01)
    few = TimeBlocks(np.array([3.0, 3.0, -5.0, 8.0]), None)  # a block without an event is none
    np.testing.assert_array_equal(few.start, [3.0, 8.0])
    assert len(TimeBlocks(np.array([2.0, 2.0, -3.0]), None).start) == 1


def test_rows_that_the_blocks_do_not_know_are_scored():
    """Validation rows: blocks without an event, or without a weighted one, and times outside."""
    y, raw, w = _rows(1, n=200)
    blocks = TimeBlocks(y, None)
    metric = TimeVaryingDeviance(blocks)
    held = np.array([0.5, -0.1, 3.0, -4.0, 900.0, 1000.0, -2000.0, 24.0])
    ones, scores = np.ones(8), raw[:8]
    want = _loss(held, scores, ones, blocks) / 5
    assert metric(held, scores) == pytest.approx(want)
    zero = np.where(held == 24.0, 0.0, 1.0)  # the only event of its block
    want = _loss(held, scores, zero, blocks) / 4
    assert metric(held, scores, zero) == pytest.approx(want)
    assert metric(held[:-1], scores[:-1]) == pytest.approx(want)
    with pytest.raises(ValueError, match="at least one event"):
        metric(held, scores, np.where(held > 0, 0.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        metric(held, np.where(scores > 1, np.nan, scores))


def test_scores_far_apart_stay_finite_and_exact():
    y, raw, w = _rows(2)
    blocks = TimeBlocks(y, w)
    want = TimeVaryingCox(blocks).weighted_grad_hess(y, raw, w)
    shifted = TimeVaryingCox(blocks).weighted_grad_hess(y, raw + 700.0, w)
    for a, b in zip(want, shifted):
        np.testing.assert_allclose(a, b, atol=1e-9)
    for scale in (1e2, 1e4):
        for v in TimeVaryingCox(blocks).weighted_grad_hess(y, scale * raw, w):
            assert np.isfinite(v).all()
        assert np.isfinite(TimeVaryingDeviance(blocks)(y, scale * raw, w))
        times = blocks.fit_baseline(y, scale * raw, w)
        assert np.isfinite(blocks.single_score(scale * raw)).all()
        assert np.isfinite(blocks.cumulative_hazard(scale * raw, np.arange(len(times)))).all()


@pytest.mark.parametrize("weighted", [True, False])
def test_the_baseline_matches_direct_sums(weighted):
    y, raw, w = _rows(4)
    blocks = TimeBlocks(y, w if weighted else None)
    times = blocks.fit_baseline(y, raw, w if weighted else None)
    w = w if weighted else np.ones(len(y))
    np.testing.assert_array_equal(times, np.unique(y[(y > 0) & (w > 0)]))
    new = np.random.default_rng(0).normal(size=(5, 2))
    curves = np.zeros((5, 1))
    for t in times:
        a = blocks.value[np.flatnonzero(blocks.start <= t).max()]
        risk = w * np.exp(raw @ (1, a))
        tied = (y == t) & (w > 0)
        d = tied.sum()
        at_risk = risk[np.abs(y) >= t].sum()
        jump = sum(w[tied].mean() / (at_risk - k / d * risk[tied].sum()) for k in range(d))
        curves = np.c_[curves, curves[:, -1] + jump * np.exp(new @ (1, a))]
    got = blocks.cumulative_hazard(new, np.arange(len(times) + 1))
    np.testing.assert_allclose(got, curves, rtol=1e-10)


@pytest.mark.parametrize("level", [-30.0, -3.0, 0.0, 3.0, 9.0])
def test_the_single_score_has_the_same_mean_curve(level):
    y, raw, _ = _rows(4, n=400)
    blocks = TimeBlocks(y, None)
    blocks.fit_baseline(y, raw, None)
    ends = np.cumsum([len(v) for v in blocks.log_hazard])
    new = raw[:50] + [level, 0.0]
    score = blocks.single_score(new)
    own, constant = (blocks.cumulative_hazard(v, ends) for v in (new, np.c_[score, np.zeros(50)]))
    if level > 0:  # nearly nobody is left
        np.testing.assert_allclose(np.exp(-constant).mean(1), np.exp(-own).mean(1), rtol=1e-8)
    else:  # hardly anybody is gone
        np.testing.assert_allclose(np.expm1(-constant).mean(1), np.expm1(-own).mean(1), rtol=1e-9)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_single_score_stays_finite_and_ordered_when_hazards_underflow():
    y, raw, _ = _rows(4)
    blocks = TimeBlocks(y, None)
    blocks.fit_baseline(y, raw, None)
    scores = blocks.single_score(np.array([[-2000.0, 10.0], [-1000.0, 10.0], [-700.0, 10.0]]))
    assert np.isfinite(scores).all() and (np.diff(scores) > 0).all()


def test_rows_are_ranked_by_their_mean_curves():
    X, y, _ = _reversing(1200, seed=3)
    model = _folds(n_estimators=400, early_stopping_rounds=30).fit(X[:800], y[:800])
    blocks = model._blocks_
    ends = np.cumsum([len(v) for v in blocks.log_hazard]) - 1
    curves = model.predict_survival_function(X[800:], model.event_times_[ends])
    by_score = curves.mean(axis=1)[np.argsort(model.predict(X[800:]))]
    assert (np.diff(by_score) < 1e-12).all()


# ---------------------------------------------------------------------- #
# The model
# ---------------------------------------------------------------------- #
def test_an_effect_that_reverses_is_predicted_better_than_with_one_score():
    X, y, alive = _reversing(1600)
    kw = dict(n_estimators=400, early_stopping_rounds=30)
    held, new, error = [(X[600:800], y[600:800])], slice(800, None), {}
    for two in (False, True):
        model = _model(time_varying=two, **kw).fit(X[:600], y[:600], eval_set=held)
        times = [0.3, 0.7, 1.0, 1.5, 2.5]
        curves = model.predict_survival_function(X[new], times)
        truth = np.column_stack([alive(np.arange(800, 1600), t) for t in times])
        error[two] = np.mean((curves - truth) ** 2)
    assert error[True] < 0.75 * error[False]
    assert 0 < model.best_iteration_ < 400
    assert model.score(X[new], y[new]) == concordance_index(_signed(y[new]), model.predict(X[new]))


@pytest.mark.parametrize("folds", [None, 4])
def test_curves_fall_from_one_and_stop_where_follow_up_ends(folds):
    X, y = _table()
    model = _folds(n_folds=folds, early_stopping_rounds=folds and 5).fit(X, y)
    np.testing.assert_array_equal(model.event_times_, np.unique(y.time[y.event]))
    s = model.predict_survival_function(X[:7])
    assert s.shape == (7, len(model.event_times_)) and (s <= 1).all() and (s > 0).all()
    assert (np.diff(s, axis=1) <= 0).all()
    end = y.time.max()
    h = model.predict_cumulative_hazard_function(X[:7], [end, 0.0, 30.0, end + 1])
    assert (h[:, 1] == 0).all() and np.isfinite(h[:, :3]).all() and np.isnan(h[:, 3]).all()
    alone = model.predict_survival_function(X[:7], [30.0])  # whatever the order of the times
    np.testing.assert_array_equal(np.exp(-h[:, 2]), alone[:, 0])


def test_expected_events_add_up_to_the_observed_ones():
    X, y = _table()
    y = y.assign(time=y.time + np.random.default_rng(1).random(len(y)))  # exact without ties
    model = _model(linear_start=False).fit(X, y)
    every = np.sort(y.time)
    own = model.predict_cumulative_hazard_function(X, every)
    own = own[np.arange(len(X)), np.searchsorted(every, y.time)]
    assert own.sum() == pytest.approx(y.event.sum())


def test_a_round_keeps_the_tree_that_gains_more_and_no_trace_of_the_other():
    X, y = _table()
    model = _model().fit(X, y)
    booster = model.booster_
    assert len(booster.trees_) == len(booster.leaf_values_) == 40
    moves = np.array([(v.bias != 0).any(axis=0) for v in booster.leaf_values_])
    assert (moves.sum(axis=1) == 1).all() and moves.any(axis=0).all()
    for kind in ("gain", "split"):
        want = np.zeros(4)
        for tree in booster.trees_:
            tree.add_importance(want, kind)
        np.testing.assert_array_equal(model.get_feature_importance(kind), want)
    raw = np.zeros((len(X), 2))
    data = RepLeafDataset(X, metadata=model.metadata_).get_raw_features()
    raw[:, 0] = model.linear_start_.predict(data)
    for tree, values in zip(booster.trees_, booster.leaf_values_):
        raw += 0.05 * values.bias[tree.apply(data)]
    np.testing.assert_allclose(model.predict(X), model._blocks_.single_score(raw), atol=1e-12)
    line = f"{moves[:, 1].sum()} of the 40 trees are for effects that change over time"
    assert line in model.summary()


def test_the_leaves_of_the_second_score_are_newton_steps_with_a_ridge_in_its_unit(monkeypatch):
    monkeypatch.setattr(time_varying, "_gain", lambda leaves, grad, hess, l2: -l2)  # keeps G
    X, y, _ = _reversing(400)
    signed = _signed(y)
    model = _model(n_estimators=1, linear_start=False, subsample=1.0).fit(X, y)
    leaf = model.booster_.trees_[0].apply(X.to_numpy())
    zero = np.zeros((400, 2))
    grad, hess = TimeVaryingCox(TimeBlocks(signed, None)).weighted_grad_hess(signed, zero, None)
    g, h = (np.bincount(leaf, v[:, 1]) for v in (grad, hess))
    want = np.c_[np.zeros(len(g)), -g / (h + 0.5**2)]  # l2_leaf is 1
    np.testing.assert_allclose(model.booster_.leaf_values_[0].bias, want, rtol=1e-10)


def test_a_leaf_with_next_to_no_hessian_does_not_throw_the_second_score_away():
    leaves = time_varying._BetterTree(ConstantLeafModel(l2=0.01), None)
    grad, hess = np.full((4, 2), -1.0), np.full((4, 2), 1e-6)
    for leaves.kept in (0, 1):
        own = leaves.fit_leaves([np.arange(2), np.arange(2, 4)], grad, hess).bias
        assert (own[:, 1 - leaves.kept] == 0).all()
        assert (own[:, leaves.kept] == 10.0).all() if leaves.kept else (own[:, 0] > 10).all()

    X, y, _ = _reversing(900)
    kw = {"n_estimators": 100, "learning_rate": 0.3, "l2_leaf": 0.01, "min_samples_leaf": 1}
    model = _model(**kw).fit(X[:600], y[:600])
    one = _model(**kw, time_varying=False).fit(X[:600], y[:600])
    assert model.score(X[600:], y[600:]) > one.score(X[600:], y[600:]) - 0.05


def test_a_second_score_that_never_gains_leaves_the_model_with_one(monkeypatch):
    X, y = _table()
    plain = _model(time_varying=False).fit(X, y)
    monkeypatch.setattr(time_varying, "_gain", lambda *args: 0.0)  # a tie keeps the first
    two = _model().fit(X, y)
    assert all((v.bias[:, 1] == 0).all() for v in two.booster_.leaf_values_)
    np.testing.assert_allclose(two.predict(X), plain.predict(X), atol=1e-9)
    np.testing.assert_allclose(
        two.predict_survival_function(X), plain.predict_survival_function(X), atol=1e-9
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_the_mean_of_the_fold_models_is_that_of_a_loop_written_by_hand(weighted):
    X, y = _table(303)
    signed = _signed(y)
    w = np.random.default_rng(1).choice([0.0, 1.0, 2.5], 303) if weighted else None
    model = _folds().fit(X, y, sample_weight=w)

    rng, part = np.random.default_rng([7, 4]), np.empty(303, int)
    counts = signed > 0 if w is None else (signed > 0) & (w > 0)
    for rows in (np.flatnonzero(counts), np.flatnonzero(~counts)):
        part[rng.permutation(rows)] = np.arange(len(rows)) % 4
    Xt = _table(50, seed=1)[0]
    new, own = [], np.empty((303, 2))
    for k in range(4):
        a, b = part != k, part == k
        weights = (None, None) if w is None else (w[a], w[b])
        learn = RepLeafDataset(X[a], signed[a], sample_weight=weights[0])
        held = RepLeafDataset(X[b], signed[b], sample_weight=weights[1], metadata=learn.metadata)
        one = _model(early_stopping_rounds=5, random_state=7).fit(learn, eval_set=[held])
        start, trees = one.linear_start_, one.booster_
        both = []
        for rows in (X, Xt):
            data = RepLeafDataset(rows, metadata=learn.metadata).get_raw_features()
            both.append(trees.predict_raw(data, None))
            both[-1][:, 0] += start.predict(data)
        level = np.average(both[0], axis=0, weights=w)
        own[b] = both[0][b] - level
        new.append(both[1] - level)
    assert np.abs(own[:, 1]).max() > 0
    blocks = TimeBlocks(signed, w)  # one clock, from all rows
    times, new = blocks.fit_baseline(signed, own, w), np.mean(new, axis=0)
    np.testing.assert_array_equal(model.event_times_, times)
    np.testing.assert_allclose(model.predict(Xt), blocks.single_score(new), atol=1e-10)
    want = blocks.cumulative_hazard(new, np.arange(1, len(times) + 1))
    np.testing.assert_allclose(model.predict_cumulative_hazard_function(Xt), want, rtol=1e-9)


def test_early_stopping_counts_weights_and_may_keep_no_tree():
    X, y = _table()
    signed, weight = _signed(y), np.r_[np.ones(60), np.zeros(40)]
    train = RepLeafDataset(X[:200], signed[:200])
    held = RepLeafDataset(X[200:], signed[200:], sample_weight=weight, metadata=train.metadata)
    fewer = RepLeafDataset(X[200:260], signed[200:260], metadata=train.metadata)
    a, b = (_model().fit(train, eval_set=[e]).evals_result_["valid_0"] for e in (held, fewer))
    assert list(a) == ["cox_deviance"] and len(a["cox_deviance"]) == 40
    np.testing.assert_allclose(a["cox_deviance"], b["cox_deviance"])
    noise = X.assign(a=0.0, b=0.0, g="x")
    noise["c"] = np.random.default_rng(3).permutation(noise["c"])
    model = _model(early_stopping_rounds=5, num_leaves=30, learning_rate=0.5)
    model.fit(noise[:200], signed[:200], eval_set=[(noise[200:], signed[200:])])
    assert model.best_iteration_ == 0 and not model.feature_importances_.any()
    line = _model(n_estimators=0, time_varying=False).fit(noise[:200], signed[:200])
    np.testing.assert_allclose(model.predict(noise), line.predict(noise), atol=1e-12)


@pytest.mark.parametrize("n_folds", [None, 4])
def test_saved_models_are_the_same_model(n_folds, tmp_path):
    X, y = _table()
    kw = dict(n_folds=n_folds, early_stopping_rounds=n_folds and 5)
    model = _folds(**kw).fit(X, y)
    model.save_model(tmp_path / "m")
    saved = json.loads((tmp_path / "m" / "model_config.json").read_text())
    assert saved["format_version"] == (12 if n_folds else 6)
    loaded = RepLeafSurvival.load_model(tmp_path / "m")
    assert loaded.get_params() == model.get_params() and loaded.time_varying is True
    # What was fitted counts, not a parameter that was changed since.
    loaded.set_params(time_varying=False).save_model(tmp_path / "again")
    again = RepLeafSurvival.load_model(tmp_path / "again")
    copied = pickle.loads(pickle.dumps(model))
    refitted = clone(model).fit(X, y)
    for other in (loaded, again, copied, refitted):
        np.testing.assert_array_equal(other.predict(X), model.predict(X))
        np.testing.assert_array_equal(
            other.predict_survival_function(X), model.predict_survival_function(X)
        )
        np.testing.assert_array_equal(other.feature_importances_, model.feature_importances_)
        assert other.summary() == model.summary() and other.score(X, y) == model.score(X, y)
        assert other.best_iteration_ == model.best_iteration_
        assert other.best_score_ == model.best_score_


@pytest.mark.parametrize("n_folds", [None, 2])
@pytest.mark.parametrize(
    ("damage", "key"),
    [
        (lambda c: c.pop("time_blocks_"), "time_blocks_"),
        (lambda c: c.update(time_blocks_=None), "time_blocks_"),
        (lambda c: c["time_blocks_"].clear(), "start.*value.*log_hazard"),
        (lambda c: c["time_blocks_"]["start"].pop(), "time_blocks_"),
        (lambda c: c["time_blocks_"]["value"].pop(), "time_blocks_"),
        (lambda c: c["time_blocks_"]["log_hazard"].pop(), "time_blocks_"),
        (lambda c: c["time_blocks_"]["log_hazard"][0].pop(), "time_blocks_"),
        (lambda c: c["time_blocks_"]["log_hazard"][0].clear(), "time_blocks_"),
    ],
)
def test_damaged_time_blocks_are_refused_at_load(tmp_path, n_folds, damage, key):
    X, y, _ = _reversing(120)
    model = _model(n_folds=n_folds, early_stopping_rounds=n_folds and 5, n_estimators=2)
    model.fit(X, y).save_model(tmp_path / "m")
    file = tmp_path / "m" / "model_config.json"
    saved = json.loads(file.read_text())
    damage(saved["config"])
    file.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match=f"model_config.json.*{key}"):
        RepLeafSurvival.load_model(tmp_path / "m")


def test_a_model_with_one_score_is_saved_as_before(tmp_path):
    X, y = _table(100)
    _model(time_varying=False, n_estimators=2).fit(X, y).save_model(tmp_path / "m")
    saved = json.loads((tmp_path / "m" / "model_config.json").read_text())
    assert saved["format_version"] == 3 and saved["objective"] == "cox"
    assert not [k for k in saved["config"] if "varying" in k or "block" in k]
    assert RepLeafSurvival().get_params()["time_varying"] is False


def test_a_new_fit_keeps_nothing_of_the_other_kind():
    X, y = _table(150)
    model = _model().fit(X, y)
    model.set_params(time_varying=False).fit(X, y)
    plain = _model(time_varying=False).fit(X, y)
    assert vars(model).keys() == vars(plain).keys()
    np.testing.assert_array_equal(model.predict(X), plain.predict(X))
    model.set_params(time_varying=True).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), _model().fit(X, y).predict(X))


def test_it_takes_every_form_of_the_data():
    X, y = _table(200)
    signed, weight = _signed(y), np.r_[np.ones(100), np.full(100, 2.0)]
    want = _model().fit(X, y).predict(X)
    np.testing.assert_array_equal(_model().fit(RepLeafDataset(X, signed)).predict(X), want)
    data = RepLeafDataset(X, signed, sample_weight=weight)
    heavy = _model().fit(X, y, sample_weight=weight).predict(X)
    np.testing.assert_array_equal(_model().fit(data).predict(X), heavy)
    assert (heavy != want).any() and data.start is None
    numbers = X[["a", "b", "c"]]
    a, b = (_model().fit(v, y).predict(v) for v in (numbers, numbers.to_numpy()))
    np.testing.assert_array_equal(a, b)
    zero = np.where(np.arange(200) < 80, 0.0, 1.0)
    out = _model(linear_start=False).fit(X, y, sample_weight=zero)
    np.testing.assert_array_equal(out.event_times_, np.unique(y.time[80:][y.event[80:]]))
    assert np.isfinite(out.predict(X)).all()


def test_the_final_fit_on_all_rows_keeps_its_own_curves():
    X, y = _table(400)
    model = _model(n_estimators=100, early_stopping_rounds=10, refit_factor=1.2)
    model.fit(X[:300], y[:300], eval_set=[(X[300:], y[300:])])
    np.testing.assert_array_equal(model.event_times_, np.unique(y.time[y.event]))
    by_hand = _model(n_estimators=model.best_iteration_).fit(X, y)
    np.testing.assert_allclose(model.predict(X), by_hand.predict(X), atol=1e-12)


@pytest.mark.parametrize("events", [1, 2, 40])
def test_few_event_times(events):
    X, _ = _table(80)
    time = np.r_[np.repeat(np.arange(1.0, events + 1), 2), np.full(80 - 2 * events, 60.0)]
    y = np.where(np.arange(80) < 2 * events, time, -time)
    if events == 40:
        y = np.where(np.arange(80) % 2, -5.0, 5.0)  # all at one time
    model = _model(min_samples_leaf=5).fit(X, y)
    s = model.predict_survival_function(X, [0.5, 5.0])
    assert (s[:, 0] == 1).all() and np.isfinite(s).all() and np.isfinite(model.predict(X)).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"time_varying": "yes"}, "time_varying must be True or False"),
        ({"time_varying": 1}, "time_varying must be True or False"),
        ({"eval_metric": "concordance"}, "time_varying.*cox_deviance"),
        ({"eval_metric": make_metric(lambda a, b: 0.0, "own")}, "time_varying.*cox_deviance"),
    ],
)
@pytest.mark.parametrize("n_folds", [None, 4])
def test_it_says_what_it_cannot_do(change, message, n_folds):
    X, y = _table(80)
    with pytest.raises(ValueError, match=message):
        _folds(n_folds=n_folds, early_stopping_rounds=n_folds and 5, **change).fit(X, y)


def test_the_default_metric_may_be_named():
    X, y = _table(80)
    want = _folds(n_estimators=5).fit(X, y).predict(X)
    named = _folds(n_estimators=5, eval_metric="cox_deviance").fit(X, y)
    np.testing.assert_array_equal(named.predict(X), want)


@pytest.mark.parametrize("n_folds", [None, 4])
def test_there_is_no_single_baseline_to_add_predict_to(n_folds):
    X, y = _table(80)
    model = _folds(n_folds=n_folds, early_stopping_rounds=n_folds and 5).fit(X, y)
    with pytest.raises(AttributeError, match="predict_cumulative_hazard_function"):
        model.log_baseline_cumulative_hazard_
    with pytest.raises(AttributeError, match="no attribute 'log_baseline"):
        _model().log_baseline_cumulative_hazard_
    assert len(_model(time_varying=False).fit(X, y).log_baseline_cumulative_hazard_)
