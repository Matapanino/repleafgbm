"""``level_cat_subsets``: one category set per level of a symmetric tree (ADR 0016).

The reference for "off" is what repleafgbm 1.14.0 did: category codes cut as
ordered numbers. The reference for "on" is a brute-force search written here
with plain loops, plus the leaf-wise subset scan on a single node.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafClassifier, RepLeafDataset, RepLeafRegressor
from repleafgbm.backends import numpy_backend as nb
from repleafgbm.core.splitter import Splitter
from repleafgbm.core.tree import TreeGrower

SEEDS = range(8)


def _fit(df, y, on=True, cls=RepLeafRegressor, numbers=("x",), **kw):
    kw = {
        "grow_policy": "symmetric", "max_depth": 3, "n_estimators": 5,
        "min_samples_leaf": 5, "min_data_per_group": 10, "leaf_model": "constant",
        "level_cat_subsets": on, **kw,
    }
    categorical = [c for c in df.columns if c not in numbers]
    return cls(**kw).fit(RepLeafDataset(df, y, categorical_features=categorical))


def _trees(model):
    return [t.to_dict() for t in model.booster_.trees_]


def _sets(model):
    """Every category set used by the model, as sets of int codes."""
    return [
        set(c.astype(int))
        for t in model.booster_.trees_
        for c in t.left_categories or []
        if c is not None
    ]


def _table(seed, n=1200, n_cats=12, missing=0.0, noise=0.3):
    """Two categorical columns and one number; effects have no order in the codes."""
    rng = np.random.default_rng(seed)
    c, d = rng.integers(0, n_cats, n), rng.integers(0, 5, n)
    x = rng.normal(size=n)
    y = rng.normal(0, 2, n_cats)[c] + rng.normal(0, 1, 5)[d] + x + rng.normal(0, noise, n)
    df = pd.DataFrame({"c": [f"c{v:02d}" for v in c], "x": x, "d": [f"d{v}" for v in d]})
    df.loc[rng.random(n) < missing, "c"] = None
    return df, y


# --------------------------------------------------------------------------- #
# Off: nothing changes
# --------------------------------------------------------------------------- #
def test_off_by_default_and_reproduces_1_14():
    """Trees and predictions written down from origin/main at c0b3161."""
    i = np.arange(600)  # no random numbers, so the table is the same everywhere
    code = (7 * i + i // 5) % 9
    x = (37 * i % 101) / 101
    effect = np.array([3.0, -1.0, 2.0, -4.0, 0.5, 5.0, -2.0, 1.0, -3.0])
    y = effect[code] * (1 + (x > 0.4)) + x
    names = np.array([f"c{c}" for c in code], dtype=object)
    names[::29] = None
    df = pd.DataFrame({"c": names, "x": x})

    model = RepLeafRegressor(
        grow_policy="symmetric", max_depth=3, n_estimators=2, learning_rate=0.5,
        min_samples_leaf=5, leaf_model="constant", split_backend="numpy",
    ).fit(RepLeafDataset(df, y, categorical_features=["c"]))

    assert model.get_params()["level_cat_subsets"] is False
    nan, t = float("nan"), 0.400990099009901
    for tree, cut, gain in zip(
        model.booster_.trees_, (2.0, 0.0), (5296.986346853404, 3250.35972456336)
    ):
        assert tree.feature.tolist() == [0, 1, 1, -1, -1, -1, -1]
        np.testing.assert_allclose(
            tree.threshold, [cut, t, t, nan, nan, nan, nan], rtol=1e-12
        )
        assert tree.left_categories is None
        np.testing.assert_allclose(tree.gain.sum(), gain, rtol=1e-12)
    np.testing.assert_allclose(
        model.predict(df.iloc[:6]),
        [1.8264216199340275, 1.901007627020776, 3.602008219076641,
         0.14991042551980382, -0.005156078776385575, 3.2401133101755555],
        rtol=1e-10,
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_off_treats_codes_exactly_like_numbers(seed):
    """Columns declared numerical never reach the category code, bit for bit."""
    df, y = _table(seed, missing=0.05)
    codes = df.assign(**{k: df[k].str[1:].astype(float) for k in ("c", "d")})
    off, plain = _fit(df, y, on=False), _fit(codes, y, numbers=("c", "x", "d"))
    for a, b in zip(off.booster_.trees_, plain.booster_.trees_):
        assert a.left_categories is None
        np.testing.assert_array_equal(a.feature, b.feature)
        np.testing.assert_array_equal(a.gain, b.gain)
    np.testing.assert_array_equal(off.predict(df), plain.predict(codes))


@pytest.mark.parametrize("policy", ["leafwise", "depthwise"])
def test_other_policies_ignore_the_option(policy):
    df, y = _table(0)
    on, off = (_fit(df, y, on=v, grow_policy=policy) for v in (True, False))
    assert _sets(on)  # these policies choose a set per node with or without it
    assert _trees(on) == _trees(off)


def test_codes_beyond_max_bins_are_still_cut_in_order():
    df, y = _table(0, n_cats=40)
    df = df[["c", "x"]]
    model = _fit(df, y, max_bins=32)
    assert _sets(model) == []
    assert _trees(model) == _trees(_fit(df, y, on=False, max_bins=32))


# --------------------------------------------------------------------------- #
# On: the right set is found
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", SEEDS)
def test_one_level_separates_an_unordered_half(seed):
    rng = np.random.default_rng(seed)
    n = 2400
    group = set(rng.permutation(12)[:6].tolist())
    code = rng.integers(0, 12, n)
    y = np.where(np.isin(code, list(group)), 5.0, -5.0) + rng.normal(0, 0.1, n)
    df = pd.DataFrame({"c": [f"c{v:02d}" for v in code], "x": rng.normal(size=n)})

    one_level = dict(max_depth=1, n_estimators=1, learning_rate=1.0)
    on, off = _fit(df, y, **one_level), _fit(df, y, on=False, **one_level)
    assert _sets(on) in ([group], [set(range(12)) - group])
    assert np.sqrt(np.mean((on.predict(df) - y) ** 2)) < 0.2
    assert np.sqrt(np.mean((off.predict(df) - y) ** 2)) > 2.0


def _level(seed, n_nodes, n=400):
    """Histograms of the nodes of one level: 9 codes, 6 number bins, 5 codes."""
    rng = np.random.default_rng(seed)
    n_bins = np.array([9, 6, 5])
    binned = np.column_stack([
        rng.choice(9, n, p=rng.dirichlet(np.ones(9))), rng.integers(0, 6, n), rng.integers(0, 5, n)
    ]).astype(np.uint16)
    binned[rng.random(n) < 0.05, 0] = 9  # missing
    binned[rng.random(n) < 0.05, 1] = 6
    node = rng.integers(0, n_nodes, n)
    grad = (
        rng.normal(0, 1, 10)[binned[:, 0]] + rng.normal(0, 0.5, 5)[binned[:, 2]]
        + 0.3 * node * rng.normal(0, 1, 10)[binned[:, 0]] + rng.normal(size=n)
    )
    hess = rng.uniform(0.2, 1.0, n)
    backend = nb.NumPySplitBackend()
    hists = [
        backend.build_histograms(binned, np.flatnonzero(node == k), grad, hess, 10)
        for k in range(n_nodes)
    ]
    return hists, n_bins


def _summed_gain(hists, n_bins, feature, left_bins, min_rows, l2):
    """Summed gain of sending ``left_bins`` and the missing bin left, or None."""
    total = 0.0
    for hist in hists:
        cells = hist[feature]
        left = sum(cells[b] for b in left_bins) + cells[n_bins[feature]]
        right = cells.sum(axis=0) - left
        if left[2] < min_rows or right[2] < min_rows:
            return None  # one node vetoes the candidate for the whole level
        parent = left + right
        total += (left[0] ** 2 / (left[1] + l2) + right[0] ** 2 / (right[1] + l2)
                  - parent[0] ** 2 / (parent[1] + l2))
    return total


def _brute_force(hists, n_bins, categorical, min_rows, l2, smooth, min_group, max_size):
    """Every (gain, feature, left bins) that ties for the best, by plain loops."""
    candidates = []
    for f, k in enumerate(n_bins):
        if not categorical[f]:
            candidates += [(f, list(range(b + 1))) for b in range(k - 1)]
            continue
        pooled = sum(h[f] for h in hists)
        able = [b for b in range(k) if pooled[b, 2] >= max(min_group, 1)]
        able.sort(key=lambda b: pooled[b, 0] / (pooled[b, 1] + smooth))
        for size in range(1, min(len(able) - 1, max_size) + 1):
            candidates += [(f, able[:size]), (f, able[-size:])]
    scored = [(_summed_gain(hists, n_bins, f, left, min_rows, l2), f, sorted(left))
              for f, left in candidates]
    scored = [s for s in scored if s[0] is not None and s[0] > 1e-12]
    top = max((s[0] for s in scored), default=0.0)
    # Without missing values a set and its complement are the same split.
    return [s for s in scored if s[0] >= top * (1 - 1e-9)]


@pytest.mark.parametrize("limits", [
    dict(min_rows=1, min_group=1, max_size=32),
    dict(min_rows=12, min_group=1, max_size=32),
    dict(min_rows=1, min_group=40, max_size=32),
    dict(min_rows=3, min_group=5, max_size=2),
])
@pytest.mark.parametrize("n_nodes", [1, 2, 4])
def test_level_search_equals_brute_force(n_nodes, limits):
    """Over all prefixes of the pooled order from both ends, and number cuts."""
    categorical = np.array([True, False, True])
    set_wins = 0
    for seed in range(25):
        hists, n_bins = _level(seed, n_nodes)
        best = _brute_force(hists, n_bins, categorical, l2=1.0, smooth=10.0, **limits)
        found = nb.find_best_level_split(
            hists, n_bins, limits["min_rows"], 1.0, categorical_mask=categorical,
            cat_smooth=10.0, min_data_per_group=limits["min_group"],
            max_cat_threshold=limits["max_size"],
        )
        if not best:
            assert found is None
            continue
        gain = best[0][0]
        feature, cut = found
        left = cut.tolist() if categorical[feature] else list(range(cut + 1))
        assert (feature, left) in [b[1:] for b in best]
        set_wins += categorical[feature]

        nodes = [nb.split_at(h, *found, n_bins, 1.0) for h in hists]
        np.testing.assert_allclose(sum(s.gain for s in nodes), gain, rtol=1e-9)
        for hist, split in zip(hists, nodes):
            n_left = sum(hist[feature, b, 2] for b in left) + hist[feature, n_bins[feature], 2]
            assert (split.n_left, split.n_right) == (n_left, hist[feature, :, 2].sum() - n_left)
    assert set_wins >= 5  # the comparison really covers sets


@pytest.mark.parametrize("seed", SEEDS)
def test_level_of_one_node_equals_the_leafwise_scan(seed):
    hists, n_bins = _level(seed, n_nodes=1)
    kw = dict(categorical_mask=np.array([True, False, True]), cat_smooth=10.0,
              min_data_per_group=5, max_cat_threshold=4)
    leafwise = nb.NumPySplitBackend().find_best_split(hists[0], n_bins, 5, 1.0, **kw)
    feature, cut = nb.find_best_level_split(hists, n_bins, 5, 1.0, **kw)
    split = nb.split_at(hists[0], feature, cut, n_bins, 1.0)
    assert (split.feature, split.bin, split.n_left, split.n_right) == (
        leafwise.feature, leafwise.bin, leafwise.n_left, leafwise.n_right)
    np.testing.assert_array_equal(split.left_categories, leafwise.left_categories)
    np.testing.assert_allclose(split.gain, leafwise.gain, rtol=1e-12)


def test_every_node_of_a_level_uses_the_same_set():
    df, y = _table(1)
    model = _fit(df, y, max_depth=4)
    with_sets = 0
    for tree in model.booster_.trees_:
        level = [0]
        while tree.feature[level[0]] >= 0:
            assert len({int(tree.feature[i]) for i in level}) == 1
            cats = [None if tree.left_categories is None or tree.left_categories[i] is None
                    else tuple(tree.left_categories[i]) for i in level]
            assert len(set(cats)) == 1
            with_sets += len(level) > 1 and cats[0] is not None
            level = [int(child[i]) for i in level for child in (tree.left, tree.right)]
        assert all(tree.feature[i] < 0 for i in level) and tree.n_leaves == len(level)
    assert with_sets  # below the root too


# --------------------------------------------------------------------------- #
# Limits
# --------------------------------------------------------------------------- #
def test_a_set_that_one_node_cannot_take_is_dropped_for_the_level():
    """Category 0 is the best set by far, but the second node has no row of it."""
    first = [[-90.0, 30.0, 30.0], [20.0, 30.0, 30.0], [30.0, 30.0, 30.0], [0.0, 0.0, 0.0]]
    second = [[0.0, 0.0, 0.0], [-3.0, 30.0, 30.0], [6.0, 30.0, 30.0], [0.0, 0.0, 0.0]]
    n_bins = np.array([3])

    def search(*nodes):
        return nb.find_best_level_split(
            [np.array([node]) for node in nodes], n_bins, 1, 1.0,
            categorical_mask=np.array([True]), min_data_per_group=1,
        )

    feature, codes = search(first)
    assert (feature, codes.tolist()) == (0, [0])
    feature, codes = search(first, second)
    assert (feature, codes.tolist()) == (0, [0, 1])


def test_min_samples_leaf_holds_in_every_leaf():
    for seed in SEEDS:
        df, y = _table(seed, missing=0.1)
        model = _fit(df, y, max_depth=4, min_samples_leaf=40)
        X = RepLeafDataset(df, metadata=model.metadata_).get_raw_features()
        assert _sets(model)
        for tree in model.booster_.trees_:
            assert np.bincount(tree.apply(X), minlength=tree.n_leaves).min() >= 40


def test_rare_categories_stay_out_of_the_set():
    df, y = _table(3)
    rare = df.index[:6]
    df.loc[rare, "c"] = "a_rare"  # code 0
    y[rare] += 50.0
    kw = dict(min_samples_leaf=1, cat_smooth=0.0, max_depth=2)
    assert all(0 not in s for s in _sets(_fit(df, y, min_data_per_group=7, **kw)))
    assert any(0 in s for s in _sets(_fit(df, y, min_data_per_group=6, **kw)))


def test_max_cat_threshold_caps_the_set_from_both_ends():
    rng = np.random.default_rng(4)
    code = rng.integers(0, 12, 2400)
    for low_end in (True, False):  # the small side has the low or the high target
        small = np.isin(code, [1, 6, 10])
        y = np.where(small == low_end, -5.0, 5.0) + rng.normal(0, 0.1, 2400)
        df = pd.DataFrame({"c": [f"c{v:02d}" for v in code], "x": rng.normal(size=2400)})
        kw = dict(max_depth=1, n_estimators=1)
        assert _sets(_fit(df, y, max_cat_threshold=3, **kw)) == [{1, 6, 10}]
        assert all(len(s) <= 2 for s in _sets(_fit(df, y, max_cat_threshold=2, **kw)))


def test_too_few_large_categories_means_no_split_on_the_column():
    """As in leaf-wise trees: no way back to an ordered cut."""
    df, y = _table(5, n=600)  # 12 categories of about 50 rows; the default asks for 100
    df = df[["c", "x"]]
    splits = {on: [set(t.feature) for t in _fit(
        df, y, on=on, min_data_per_group=100).booster_.trees_] for on in (True, False)}
    assert all(0 not in features for features in splits[True])
    assert any(0 in features for features in splits[False])


def test_missing_and_unseen_go_left_and_absent_categories_go_right():
    df, y = _table(6, missing=0.1)
    seen = sorted(df["c"].dropna().unique())
    df["c"] = pd.Categorical(df["c"], categories=[*seen, "declared"])
    model = _fit(df, y, max_depth=1)
    assert len(_sets(model)) == len(model.booster_.trees_)

    probe = pd.DataFrame({"c": [None, "never seen", "declared"], "x": 0.0, "d": "d0"})
    X = RepLeafDataset(probe, metadata=model.metadata_).get_raw_features()
    X_train = RepLeafDataset(df, metadata=model.metadata_).get_raw_features()
    for tree in model.booster_.trees_:
        assert tree.apply(X).tolist() == [0, 0, 1]
        in_set = np.isin(X_train[:, 0], tree.left_categories[0])
        np.testing.assert_array_equal(
            tree.apply(X_train) == 0, in_set | np.isnan(X_train[:, 0]))


def test_column_sampling_maps_sets_back_to_their_own_column():
    """Searching some columns must equal searching a table made of only those."""
    df, y = _table(7, missing=0.05)
    data = RepLeafDataset(df, y, categorical_features=["c", "d"])
    X = data.get_raw_features()[:, ::-1]  # d, x, c: the sampled columns move
    grad, hess = -(y - y.mean()), np.ones_like(y)
    kw = dict(min_samples_leaf=5, min_data_per_group=10, level_cat_subsets=True)
    grow = dict(max_depth=3, grow_policy="symmetric")
    full = Splitter(X, categorical_indices=[0, 2], **kw)
    for columns, categorical in (([1, 2], [1]), ([2], [0]), ([0, 2], [0, 1])):
        sampled, _ = TreeGrower(full, **grow).grow(grad, hess, features=np.array(columns))
        alone, _ = TreeGrower(
            Splitter(X[:, columns], categorical_indices=categorical, **kw), **grow
        ).grow(grad, hess)
        assert sampled.left_categories is not None
        inner = alone.feature >= 0
        np.testing.assert_array_equal(
            sampled.feature[inner], np.array(columns)[alone.feature[inner]])
        np.testing.assert_array_equal(sampled.apply(X), alone.apply(X[:, columns]))


def test_row_and_column_sampling_through_the_estimator():
    df, y = _table(8)
    kw = dict(subsample=0.7, subsample_freq=1, colsample_bytree=0.67, n_estimators=12)
    model = _fit(df, y, **kw)
    assert _sets(model)
    for tree, features in zip(model.booster_.trees_, model.booster_.sampled_features_):
        assert set(tree.feature[tree.feature >= 0]) <= set(features)
    assert _trees(model) == _trees(_fit(df, y, **kw))


def test_table_with_only_categorical_columns():
    df, y = _table(9)
    df = df[["c", "d"]]
    model = _fit(df, y, n_estimators=40)
    assert _sets(model)
    residual = y - model.predict(df)
    off = y - _fit(df, y, on=False, n_estimators=40).predict(df)
    assert residual.std() < 0.95 * off.std()


# --------------------------------------------------------------------------- #
# Tasks, backends, files, routing
# --------------------------------------------------------------------------- #
def _task(task, seed):
    df, y = _table(seed, missing=0.05)
    if task == "regression":
        return RepLeafRegressor, df, y
    cuts = [0.5] if task == "binary" else [0.33, 0.66]
    return RepLeafClassifier, df, np.digitize(y, np.quantile(y, cuts))


def _scores(model, df):
    return model.predict_proba(df) if hasattr(model, "predict_proba") else model.predict(df)


@pytest.mark.parametrize("leaf_model", ["constant", "embedded_linear"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_tasks_files_and_routing(task, leaf_model, tmp_path):
    cls, df, y = _task(task, seed=10)
    model = _fit(df, y, cls=cls, leaf_model=leaf_model)
    assert _sets(model)
    before = _scores(model, df)

    model.save_model(tmp_path / "m")
    saved = json.loads((tmp_path / "m" / "model_config.json").read_text())
    assert saved["format_version"] == (5 if task == "multiclass" else 3)  # as without sets
    loaded = cls.load_model(tmp_path / "m")
    assert loaded.get_params()["level_cat_subsets"] is True
    assert _trees(loaded) == _trees(model)
    np.testing.assert_array_equal(_scores(loaded, df), before)

    new = df.copy()
    new.loc[new.index[:50], "c"] = "never seen"
    X = RepLeafDataset(new, metadata=model.metadata_).get_raw_features()
    for tree in model.booster_.trees_:
        np.testing.assert_array_equal(tree.apply(X), tree._apply_numpy(X))


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_backends_grow_the_same_trees(task):
    pytest.importorskip("repleafgbm_native", reason="Rust extension not built")
    for seed in range(4):
        cls, df, y = _task(task, seed)
        numpy_, auto = (
            _fit(df, y, cls=cls, split_backend=b) for b in ("numpy", "auto")
        )
        assert type(auto.booster_.split_backend_).__name__ == "RustSplitBackend"
        assert _sets(numpy_)
        assert _trees(numpy_) == _trees(auto)
        np.testing.assert_allclose(_scores(numpy_, df), _scores(auto, df), rtol=1e-9)


def test_saved_config_differs_from_1_14_only_by_the_new_key(tmp_path):
    df, y = _table(0)
    _fit(df, y, on=False).save_model(tmp_path / "m")
    config = json.loads((tmp_path / "m" / "model_config.json").read_text())["config"]
    assert config["level_cat_subsets"] is False
    del config["level_cat_subsets"]  # what a model saved by 1.14.0 looks like
    path = tmp_path / "m" / "model_config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "config": config}))
    assert RepLeafRegressor.load_model(tmp_path / "m").level_cat_subsets is False
