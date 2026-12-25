"""Pair columns, oblivious growth, category sets per level, and line steps together.

Each option (ADR 0014 to 0017) has its own test file. Here all four are on at once, and
the tests check that pairs, category sets, nodes that sit a level out, and lines really
occur in the fitted model.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafClassifier, RepLeafDataset, RepLeafRegressor
from repleafgbm.backends import NumPySplitBackend
from repleafgbm.backends import numpy_backend as nb
from repleafgbm.core import leaf_models as leaf_module
from repleafgbm.core import tree as tree_module
from repleafgbm.core.pair_growth import PairTreeGrower
from repleafgbm.core.split_pairs import PairPool
from repleafgbm.core.splitter import Splitter
from repleafgbm.core.tree import TreeGrower

FOUR = dict(
    grow_policy="oblivious", max_depth=5, level_cat_subsets=True, min_data_per_group=10,
    split_pairs=1.0, linear_steps=20, subsample=0.8, subsample_freq=1,
)
KW = dict(FOUR, colsample_bytree=0.7, n_estimators=12, leaf_model="constant")
# Squares of the huge columns overflow in the linear leaves, with or without the options.
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered")


def _table(seed, n=1500):
    """Missing values, huge values, a constant, and categories whose codes mean nothing."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    kind, size = rng.integers(0, 12, n), rng.integers(0, 5, n)
    y = 2.0 * x[:, 0] + 3.0 * (x[:, 1] > x[:, 2]) + rng.normal(0, 2, 12)[kind]
    df = pd.DataFrame(x, columns=["a", "b", "c", "d", "huge", "large"])
    df[["huge", "large"]] *= 1e200  # their product is infinite, hence a missing pair value
    df["same"] = 1.0
    for name, codes, n_codes in (("kind", kind, 12), ("size", size, 5)):
        codes = np.where(rng.random(n) < 0.05, -1, codes)
        df[name] = pd.Categorical.from_codes(codes, [f"{name}{v:02d}" for v in range(n_codes)])
    df.loc[rng.random(n) < 0.05, "d"] = np.nan
    return df, y + 0.5 * rng.normal(size=n), rng.uniform(0.1, 3.0, n)


def _task(task, seed):
    df, y, weight = _table(seed)
    if task == "regression":
        return RepLeafRegressor, df, y, weight
    cuts = [0.5] if task == "binary" else [0.33, 0.66]
    return RepLeafClassifier, df, np.digitize(y, np.quantile(y, cuts)), weight


def _used(model):
    """How often each option left a trace in the fitted model."""
    used = dict(pairs=0, sets=0, sat_out=0)
    for tree in model.booster_.trees_:
        used["pairs"] += tree.split_pairs is not None
        used["sets"] += tree.left_categories is not None
        level = [0]
        while level:
            inner = [i for i in level if tree.feature[i] >= 0]
            cats = tree.left_categories or [None] * len(tree.feature)
            rules = {
                (tree.feature[i], tree.threshold[i] if cats[i] is None else tuple(cats[i]))
                for i in inner
            }
            # A level has one rule. A node with another one sat out and split later.
            used["sat_out"] += len(rules) > 1
            level = [child[i] for i in inner for child in (tree.left, tree.right)]
    lines = getattr(model.booster_, "linear_terms_", None)
    used["lines"] = 0 if lines is None else lines.n_terms
    return used


def _assert_same_model(a, b, df):
    assert [t.to_dict() for t in a.booster_.trees_] == [t.to_dict() for t in b.booster_.trees_]
    lines = [getattr(m.booster_, "linear_terms_", None) for m in (a, b)]
    assert (lines[0] is None) == (lines[1] is None)
    if lines[0] is not None:
        first, second = (terms.to_arrays() for terms in lines)
        assert first.keys() == second.keys()
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
    np.testing.assert_array_equal(a._predict_raw(df), b._predict_raw(df))


# ------------------------------------------------------------------ backends


@pytest.mark.parametrize("leaf_model", ["constant", "embedded_linear"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_all_four_numpy_equals_rust(task, leaf_model):
    pytest.importorskip("repleafgbm_native")
    for seed in range(4):
        cls, df, y, weight = _task(task, seed)
        kw = dict(KW, leaf_model=leaf_model, random_state=seed)
        if task == "multiclass":  # not supported by the lines; the other three are
            kw.update(linear_steps=0, n_estimators=4)
        a, b = (
            cls(**kw, split_backend=name).fit(df, y, sample_weight=weight)
            for name in ("numpy", "rust")
        )
        used = _used(a)
        assert used.pop("lines") or task == "multiclass"
        assert all(used.values()), used
        _assert_same_model(a, b, df)
        assert np.isfinite(a._predict_raw(df)).all()


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_all_four_without_native(task, monkeypatch):
    """No compiled extension at all: also routing and leaf fits run in NumPy."""
    pytest.importorskip("repleafgbm_native")
    cls, df, y, weight = _task(task, seed=0)
    kw = dict(KW, leaf_model="embedded_linear")
    with_native = cls(**kw).fit(df, y, sample_weight=weight)
    want = with_native._predict_raw(df)

    monkeypatch.setitem(sys.modules, "repleafgbm_native", None)  # importing it now fails
    monkeypatch.setattr(tree_module, "_native", None)
    monkeypatch.setattr(leaf_module, "_native", None)
    without = cls(**kw).fit(df, y, sample_weight=weight)
    assert isinstance(without.booster_.split_backend_, NumPySplitBackend)
    assert all(_used(without).values())
    for a, b in zip(with_native.booster_.trees_, without.booster_.trees_):
        np.testing.assert_array_equal(a.feature, b.feature)
    # Linear leaves agree to rounding only, and so do the gradients of later rounds.
    np.testing.assert_allclose(without._predict_raw(df), want, rtol=1e-7, atol=1e-9)
    # The model itself predicts the same whatever does the routing.
    np.testing.assert_allclose(with_native._predict_raw(df), want, rtol=1e-12)


# ------------------------------------------------------------- the whole fit


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_all_four_early_stop_refit_save_load(task, tmp_path):
    cls, df, y, _ = _task(task, seed=1)
    kw = dict(KW, n_estimators=300, learning_rate=0.3)
    stop = dict(early_stopping_rounds=5)
    parts = (df[:1000], y[:1000]), dict(eval_set=[(df[1000:], y[1000:])])
    stopped = cls(**kw, **stop).fit(*parts[0], **parts[1])
    assert stopped.best_iteration_ < stopped.booster_.n_trees < 300
    model = cls(**kw, **stop, refit_factor=1.2).fit(*parts[0], **parts[1])
    assert all(_used(model).values())

    rounds = round(1.2 * stopped.best_iteration_)
    assert model.best_iteration_ == model.booster_.n_trees == rounds
    assert max(model.booster_.linear_terms_.round) < rounds
    _assert_same_model(model, cls(**dict(kw, n_estimators=rounds)).fit(df, y), df)

    model.save_model(tmp_path / "m")
    config = json.loads((tmp_path / "m" / "model_config.json").read_text())
    assert config["format_version"] == 11
    loaded = cls.load_model(tmp_path / "m")
    probe = df.astype({"kind": object})
    probe.loc[:50, "kind"] = "never seen"
    probe.loc[25:75, ["a", "b", "size"]] = np.nan
    _assert_same_model(loaded, model, df)
    _assert_same_model(loaded, model, probe)
    assert {k: v for k, v in loaded.get_params().items() if k in FOUR} == FOUR
    assert {k: getattr(loaded.booster_.params, k) for k in FOUR} == FOUR


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_the_scores_of_the_held_out_rows_are_those_of_the_model(task):
    cls, df, y, weight = _task(task, seed=2)
    model = cls(**KW, eval_metric="rmse").fit(
        df[:1000], y[:1000], sample_weight=weight[:1000], eval_set=[(df[1000:], y[1000:])]
    )
    assert all(_used(model).values())
    X = RepLeafDataset(df[1000:], metadata=model.metadata_).get_raw_features()
    for n, kept in enumerate(model.evals_result_["valid_0"]["rmse"], start=1):
        pred = model.booster_.objective.transform(model.booster_.predict_raw(X, None, n_trees=n))
        assert np.sqrt(np.mean((pred - y[1000:]) ** 2)) == pytest.approx(kept, rel=1e-9)


# ------------------------------------------------------------- inside a tree


def test_training_partition_equals_prediction_routing():
    """Rows reach a leaf through bins while training and through raw values afterwards."""
    df, y, _ = _table(3)
    data = RepLeafDataset(df, y)
    X, categorical = data.get_raw_features(), data.metadata.routing_categorical_indices
    splitter = Splitter(
        X, min_samples_leaf=5, categorical_indices=categorical, min_data_per_group=10,
        level_cat_subsets=True,
    )
    numeric = np.setdiff1d(np.arange(X.shape[1]), categorical)
    grower = PairTreeGrower(
        TreeGrower(splitter, max_depth=5, grow_policy="oblivious"),
        PairPool(X, numeric, n_pairs=8, keep=0.5, rng=np.random.default_rng(0)),
        X,
    )
    rng = np.random.default_rng(1)
    both = 0
    for _ in range(15):
        rows = np.sort(rng.choice(len(y), 1000, replace=False))
        grad = -(y + 2.0 * rng.normal(size=len(y)))
        tree, leaf_rows = grower.grow(grad, np.ones(len(y)), rows)
        both += tree.split_pairs is not None and tree.left_categories is not None
        leaf = tree.apply(X)
        for k, members in enumerate(leaf_rows):
            assert len(members) >= 5
            np.testing.assert_array_equal(leaf[members], k)
        assert sum(map(len, leaf_rows)) == len(rows)
    assert both >= 5


def test_oblivious_node_sits_out_a_set():
    """Category 0 is the best set by far, but the second node has no row of it."""
    first = [[-90.0, 30.0, 30.0], [20.0, 30.0, 30.0], [30.0, 30.0, 30.0], [0.0, 0.0, 0.0]]
    second = [[0.0, 0.0, 0.0], [-3.0, 30.0, 30.0], [6.0, 30.0, 30.0], [0.0, 0.0, 0.0]]
    hists = [np.array([node]) for node in (first, second)]

    def search(require_all):
        feature, codes = nb.find_best_level_split(
            hists, np.array([3]), 1, 1.0, require_all,
            categorical_mask=np.array([True]), min_data_per_group=1,
        )
        return feature, codes.tolist()

    assert search(require_all=True) == (0, [0, 1])  # the veto of symmetric trees
    assert search(require_all=False) == (0, [0])


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_a_node_that_sat_out_a_set_splits_at_a_later_level(backend):
    """``kind`` varies only where x = 0, and ``z`` matters only where x = 1."""
    n = 400
    x, z = np.arange(n) % 2, np.arange(n) // 2 % 2
    kind = np.where(x == 1, "u", np.array(["u", "v", "w"])[np.arange(n) // 4 % 3])
    y = 50.0 * x - 10.0 * (kind == "v") + 1.0 * x * z
    df = pd.DataFrame({"x": x.astype(float), "z": z.astype(float), "kind": pd.Categorical(kind)})
    common = dict(
        n_estimators=1, learning_rate=1.0, l2_leaf=0.0, max_depth=3, min_samples_leaf=5,
        leaf_model="constant", level_cat_subsets=True, min_data_per_group=1,
        split_backend=backend,
    )
    model = RepLeafRegressor(grow_policy="oblivious", **common).fit(df, y)
    tree = model.booster_.trees_[0]
    left, right = tree.left[0], tree.right[0]
    assert tree.feature[[0, left, right]].tolist() == [0, 2, 1]  # x, then kind | z
    # "v" against the rest, one level before the split on z.
    assert tree.left_categories[left].tolist() in ([1.0], [0.0, 2.0])
    np.testing.assert_allclose(model.predict(df), y, atol=1e-9)
    veto = RepLeafRegressor(grow_policy="symmetric", **common).fit(df, y)
    assert veto.booster_.trees_[0].left_categories is None


# ---------------------------------------------------------- tables at the edge


@pytest.mark.parametrize("backend", ["numpy", "auto"])
@pytest.mark.parametrize("table", ["one row", "all categorical", "one numeric"])
def test_all_four_degenerate(table, backend, tmp_path):
    df, y, _ = _table(4)
    columns = {
        "one row": list(df), "all categorical": ["kind", "size"], "one numeric": ["a", "kind"],
    }
    df = df[columns[table]]
    model = RepLeafRegressor(**KW, split_backend=backend)
    if table == "one row":
        df, y = df[:1], y[:1]
        model.fit(df, y)
    else:
        with pytest.warns(UserWarning, match="split_pairs has no effect"):
            model.fit(df, y)
    used = _used(model)
    assert used["pairs"] == 0
    assert (used["sets"] > 0) == (table != "one row")
    assert (used["lines"] > 0) == (table == "one numeric")
    if table == "one row":
        assert model.predict(df) == pytest.approx(y)
    else:
        assert np.std(y - model.predict(df)) < np.std(y)
    model.save_model(tmp_path / "m")
    config = json.loads((tmp_path / "m" / "model_config.json").read_text())
    assert config["format_version"] == (11 if table == "one numeric" else 3)
    loaded = RepLeafRegressor.load_model(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict(df), model.predict(df))
