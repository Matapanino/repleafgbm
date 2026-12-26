"""``split_pairs``: trees that may split on pair columns drawn from raw features."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafClassifier, RepLeafRegressor
from repleafgbm.core.pair_growth import PairTreeGrower
from repleafgbm.core.serialization import FORMAT_VERSION
from repleafgbm.core.split_pairs import PairPool, SplitPairs
from repleafgbm.core.splitter import Splitter
from repleafgbm.core.tree import TreeGrower

KW = dict(n_estimators=40, num_leaves=8, leaf_model="constant", min_samples_leaf=5)


def _product_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    return X, X[:, 0] * X[:, 1] + 0.05 * rng.normal(size=n)


def _rmse(model, X, y):
    return float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))


def test_off_by_default_and_identical_to_not_passing_it():
    X, y = _product_data()
    base = RepLeafRegressor(**KW, subsample=0.8, subsample_freq=1).fit(X, y)
    off = RepLeafRegressor(**KW, subsample=0.8, subsample_freq=1, split_pairs=0).fit(X, y)
    np.testing.assert_array_equal(base.predict(X), off.predict(X))
    assert all(t.split_pairs is None for t in off.booster_.trees_)


def test_pairs_learn_a_product_that_axis_splits_miss():
    X, y = _product_data()
    Xt, yt = _product_data(seed=1)
    plain = RepLeafRegressor(**KW).fit(X, y)
    pairs = RepLeafRegressor(**KW, split_pairs=2.0).fit(X, y)
    assert _rmse(pairs, Xt, yt) < 0.6 * _rmse(plain, Xt, yt)


POLICIES = ["leafwise", "depthwise", "symmetric", "oblivious"]


@pytest.mark.parametrize("policy", POLICIES)
def test_training_partition_equals_prediction_routing(policy):
    """The rows a leaf was grown on (binned path) are the rows ``apply`` sends there."""
    X, y = _product_data()
    X[::17, 2] = np.nan
    X[5, 0], X[6, 1], X[7, 3] = 1e200, -1e200, 1e-300
    splitter = Splitter(X, max_bins=64, min_samples_leaf=5)
    grower = PairTreeGrower(
        TreeGrower(splitter, num_leaves=12, max_depth=4, grow_policy=policy),
        PairPool(X, np.arange(4), n_pairs=8, keep=0.5, rng=np.random.default_rng(0)),
        X,
    )
    rng = np.random.default_rng(1)
    n_pair_trees = 0
    for _ in range(15):
        rows = np.sort(rng.choice(len(y), 400, replace=False))
        grad = -(y + rng.normal(size=len(y)))
        tree, leaf_rows = grower.grow(grad, np.ones(len(y)), rows)
        n_pair_trees += tree.split_pairs is not None
        leaf = tree.apply(X)
        for k, members in enumerate(leaf_rows):
            np.testing.assert_array_equal(leaf[members], k)
        assert sum(len(m) for m in leaf_rows) == len(rows)
    assert n_pair_trees >= 10


def test_trees_keep_only_the_pairs_they_use():
    X, y = _product_data()
    model = RepLeafRegressor(**KW, split_pairs=5.0).fit(X, y)
    for tree in model.booster_.trees_:
        used = np.unique(tree.feature[tree.feature >= X.shape[1]]) - X.shape[1]
        n_pairs = 0 if tree.split_pairs is None else len(tree.split_pairs)
        np.testing.assert_array_equal(used, np.arange(n_pairs))


@pytest.mark.parametrize("policy", ["leafwise", "depthwise"])
def test_numpy_and_rust_pick_the_same_column_among_ties(policy):
    """Several columns can give one partition; unseen rows show which one was used."""
    pytest.importorskip("repleafgbm_native")
    for seed in range(8):
        X, y = _product_data(500, seed)
        X, y = X[:, :3], y + (X[:, 0] > X[:, 2])
        kw = dict(KW, n_estimators=30, max_depth=4, grow_policy=policy, split_pairs=1.0)
        kw["random_state"] = seed
        a, b = (RepLeafRegressor(**kw, split_backend=name).fit(X, y) for name in ("numpy", "rust"))
        for s, t in zip(a.booster_.trees_, b.booster_.trees_):
            np.testing.assert_array_equal(s.feature, t.feature)
            np.testing.assert_array_equal(s.threshold, t.threshold)
        unseen = np.random.default_rng(100 + seed).normal(size=(500, 3))
        np.testing.assert_allclose(a.predict(unseen), b.predict(unseen), rtol=1e-9)


@pytest.mark.parametrize("kind", ["regression", "binary", "multiclass", "multioutput"])
def test_save_load_and_pickle_keep_predictions(tmp_path, kind):
    X, y = _product_data()
    if kind == "regression":
        model = RepLeafRegressor(**KW, split_pairs=1.0).fit(X, y)
    elif kind == "multioutput":
        model = RepLeafRegressor(**KW, split_pairs=1.0).fit(X, np.column_stack([y, -y]))
    else:
        labels = np.digitize(y, [0.0] if kind == "binary" else [-0.5, 0.5])
        model = RepLeafClassifier(**KW, split_pairs=1.0).fit(X, labels)
    assert any(t.split_pairs is not None for t in model.booster_.trees_)
    call = "predict" if kind in ("regression", "multioutput") else "predict_proba"
    want = getattr(model, call)(X)
    model.save_model(tmp_path / "m")
    for again in (type(model).load_model(tmp_path / "m"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(getattr(again, call)(X), want)
    version = json.loads((tmp_path / "m" / "model_config.json").read_text())["format_version"]
    assert version == 10 < FORMAT_VERSION


def test_models_without_pairs_keep_their_format(tmp_path):
    X, y = _product_data()
    RepLeafRegressor(**KW).fit(X, y).save_model(tmp_path / "m")
    assert json.loads((tmp_path / "m" / "model_config.json").read_text())["format_version"] == 3
    assert "split_pairs" not in (tmp_path / "m" / "tree_ensemble.json").read_text()


@pytest.mark.parametrize("kind", ["gain", "split"])
def test_importance_credits_both_source_features(kind):
    X, y = _product_data()
    model = RepLeafRegressor(**KW, split_pairs=2.0).fit(X, y)
    importance = model.get_feature_importance(kind)
    trees = model.booster_.trees_
    total = sum(t.gain.sum() if kind == "gain" else (t.feature >= 0).sum() for t in trees)
    assert importance.shape == (4,) and importance.sum() == pytest.approx(total)
    assert set(np.argsort(importance)[-2:]) == {0, 1}


def test_categorical_columns_are_never_sources():
    X, y = _product_data()
    df = pd.DataFrame(X, columns=list("abcd"))
    df["k"] = pd.Categorical(np.where(X[:, 2] > 0, "u", "v"))
    model = RepLeafRegressor(**KW, split_pairs=2.0).fit(df, y)
    pairs = [t.split_pairs for t in model.booster_.trees_ if t.split_pairs is not None]
    sources = {int(i) for p in pairs for i in (*p.left, *p.right)}
    assert sources and 4 not in sources


def test_fewer_than_two_numeric_columns_means_no_pairs_and_a_warning(recwarn):
    X, y = _product_data()
    one = pd.DataFrame({"x": X[:, 0], "k": pd.Categorical(np.where(X[:, 2] > 0, "u", "v"))})
    for table in (X[:, :1], one, one[["k"]]):
        with pytest.warns(UserWarning, match="split_pairs.*two numerical"):
            model = RepLeafRegressor(**KW, split_pairs=2.0).fit(table, y)
        assert all(t.split_pairs is None for t in model.booster_.trees_)
        recwarn.clear()
        RepLeafRegressor(**KW).fit(table, y)
        assert not recwarn.list  # nothing to say when the option is off


def test_same_seed_same_model():
    X, y = _product_data()
    kw = dict(KW, split_pairs=1.0, split_pair_keep=0.8)
    a, b, c = (RepLeafRegressor(**kw, random_state=s).fit(X, y).predict(X) for s in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize(
    "bad",
    [
        dict(split_pairs=-1.0),
        dict(split_pairs=float("nan")),
        dict(split_pairs=1.0, split_pair_keep=1.5),
    ],
)
def test_invalid_values_are_rejected(bad):
    X, y = _product_data(100)
    with pytest.raises(ValueError, match="split_pair"):
        RepLeafRegressor(**KW, **bad).fit(X, y)


def test_pool_keeps_the_useful_pairs_and_replaces_the_rest():
    X = np.random.default_rng(0).normal(size=(50, 6))
    pool = PairPool(X, np.arange(6), n_pairs=10, keep=0.3, rng=np.random.default_rng(0))
    before = pool.refresh()
    gains = np.zeros(10)
    gains[[2, 5, 7]] = [3.0, 1.0, 2.0]
    pool.credit(gains)
    after = pool.refresh()
    assert len(after) == 10
    for k in (2, 5, 7):
        np.testing.assert_array_equal(after.compute(X)[:, k], before.compute(X)[:, k])
    same = (after.compute(X) == before.compute(X)).all(axis=0)
    assert same.sum() <= 5


def test_no_joined_matrix_is_alive_while_the_next_pairs_are_computed(monkeypatch):
    """The pair values are the largest array of a fit; the last tree's matrices must be gone."""
    pytest.importorskip("repleafgbm_native")
    X, y = _product_data()
    splitters, seen = [], []
    init, compute = Splitter.__init__, SplitPairs.compute

    def record(self, *args, **kwargs):
        init(self, *args, **kwargs)
        splitters.append(self)

    def check(self, X_raw):
        seen.append((splitters[0].binned.shape[1], splitters[0].backend._binned_fmajor))
        return compute(self, X_raw)

    monkeypatch.setattr(Splitter, "__init__", record)
    monkeypatch.setattr(SplitPairs, "compute", check)
    RepLeafRegressor(**{**KW, "n_estimators": 3}, split_pairs=1.0, split_backend="rust").fit(X, y)
    assert seen == [(4, None)] * 3
