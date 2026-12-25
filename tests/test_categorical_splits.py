"""Tests for native categorical subset splits (Phase 8)."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafClassifier, RepLeafDataset, RepLeafRegressor


def _subset_frame(n=600, seed=0, noise=0.05):
    """Target depends on a NON-contiguous category subset: codes for
    {a,d,e} are {0,3,4} after sorted-ordinal encoding, so a single ordered
    threshold cannot separate the groups but one subset split can."""
    rng = np.random.default_rng(seed)
    cat = rng.choice(list("abcde"), size=n)
    high = np.isin(cat, ["a", "d", "e"])
    y = np.where(high, 5.0, -5.0) + rng.normal(0.0, noise, n)
    df = pd.DataFrame({"c": cat, "x": rng.normal(size=n)})
    return df, y


def test_single_subset_split_separates_noncontiguous_groups():
    df, y = _subset_frame()
    model = RepLeafRegressor(
        n_estimators=1, learning_rate=1.0, num_leaves=2,  # exactly one split
        min_samples_leaf=10, leaf_model="constant", random_state=42,
    )
    model.fit(RepLeafDataset(df, y, categorical_features=["c"]))

    tree = model.booster_.trees_[0]
    assert tree.left_categories is not None
    cats = [c for c in tree.left_categories if c is not None]
    assert len(cats) == 1  # the single split is categorical
    # The chosen subset is exactly one of the two true groups.
    assert set(cats[0].astype(int)) in ({0, 3, 4}, {1, 2})

    pred = model.predict(df)
    assert float(np.sqrt(np.mean((pred - y) ** 2))) < 0.2  # group means recovered


def test_ordered_threshold_cannot_do_this_in_one_split():
    """Control: same data with the category treated as numeric codes needs
    more than one split, so a 2-leaf tree must do much worse."""
    df, y = _subset_frame()
    codes = df["c"].map({c: i for i, c in enumerate(sorted(df["c"].unique()))})
    X = np.column_stack([codes.to_numpy(float), df["x"].to_numpy()])
    model = RepLeafRegressor(
        n_estimators=1, learning_rate=1.0, num_leaves=2,
        min_samples_leaf=10, leaf_model="constant", random_state=42,
    )
    model.fit(X, y)  # no categorical declaration -> ordered scan
    pred = model.predict(X)
    assert float(np.sqrt(np.mean((pred - y) ** 2))) > 2.0


def test_apply_matches_training_partition_and_routing_rules():
    df, y = _subset_frame(n=800, seed=3, noise=0.3)
    train = RepLeafDataset(df, y, categorical_features=["c"])
    model = RepLeafRegressor(
        n_estimators=60, num_leaves=8, min_samples_leaf=10,
        leaf_model="embedded_linear", random_state=42,
    )
    model.fit(train)

    # Missing and unseen categories route via NaN -> missing_left (left).
    df_new = df.iloc[:6].copy()
    df_new.loc[df_new.index[0], "c"] = None
    df_new.loc[df_new.index[1], "c"] = "unseen"
    pred = model.predict(df_new)
    assert np.isfinite(pred).all()

    # In-sample predictions are consistent between fit-time partitions and
    # apply()-based prediction (training loss is small).
    pred_tr = model.predict(df)
    assert float(np.sqrt(np.mean((pred_tr - y) ** 2))) < 1.0


def test_categorical_split_roundtrip(tmp_path):
    df, y = _subset_frame(n=500, seed=5, noise=0.2)
    train = RepLeafDataset(df, y, categorical_features=["c"])
    model = RepLeafRegressor(
        n_estimators=8, num_leaves=6, min_samples_leaf=10, random_state=42
    )
    model.fit(train)
    assert any(t.left_categories is not None for t in model.booster_.trees_)
    pred = model.predict(df)

    model.save_model(tmp_path / "m")
    cfg = json.loads((tmp_path / "m" / "model_config.json").read_text())
    assert cfg["format_version"] == 3
    loaded = RepLeafRegressor.load_model(tmp_path / "m")
    np.testing.assert_allclose(loaded.predict(df), pred)


def test_min_samples_leaf_respected_with_categorical_splits():
    df, y = _subset_frame(n=600, seed=7, noise=0.5)
    train = RepLeafDataset(df, y, categorical_features=["c"])
    model = RepLeafRegressor(
        n_estimators=3, num_leaves=16, min_samples_leaf=40,
        leaf_model="constant", random_state=42,
    )
    model.fit(train)
    X_raw = train.get_raw_features()
    for tree in model.booster_.trees_:
        counts = np.bincount(tree.apply(X_raw))
        assert counts[counts > 0].min() >= 40


def test_determinism_with_categorical_splits():
    df, y = _subset_frame(n=500, seed=9, noise=0.3)
    kwargs = dict(n_estimators=8, num_leaves=8, min_samples_leaf=10, random_state=42)
    p1 = (RepLeafRegressor(**kwargs)
          .fit(RepLeafDataset(df, y, categorical_features=["c"])).predict(df))
    p2 = (RepLeafRegressor(**kwargs)
          .fit(RepLeafDataset(df, y, categorical_features=["c"])).predict(df))
    np.testing.assert_allclose(p1, p2)


def test_high_cardinality_falls_back_to_ordered():
    rng = np.random.default_rng(11)
    n = 400
    cat = rng.integers(0, 300, n).astype(str)  # 300 categories
    y = rng.normal(size=n)
    df = pd.DataFrame({"c": cat, "x": rng.normal(size=n)})
    model = RepLeafRegressor(
        n_estimators=3, num_leaves=4, min_samples_leaf=10,
        max_bins=128, random_state=42,  # 300 > 128 -> ordered fallback
    )
    model.fit(RepLeafDataset(df, y, categorical_features=["c"]))
    assert all(t.left_categories is None for t in model.booster_.trees_)
    assert model.predict(df).shape == (n,)


def test_min_data_per_group_excludes_rare_categories():
    """A 6-row extreme category must not enter the left subset under the
    default guard; relaxing the guard lets it in."""
    rng = np.random.default_rng(17)
    n = 606
    cat = np.array(["a", "b", "c"])[rng.integers(0, 3, n)]
    cat[:6] = "z"  # rare category with extreme target
    y = np.where(np.isin(cat, ["a", "z"]), 4.0, -4.0) + rng.normal(0, 0.2, n)
    y[:6] += 30.0
    df = pd.DataFrame({"c": cat, "x": rng.normal(size=n)})

    def left_sets(model):
        out = []
        for t in model.booster_.trees_:
            for cats in t.left_categories or []:
                if cats is not None:
                    out.append(set(cats.astype(int)))
        return out

    train = RepLeafDataset(df, y, categorical_features=["c"])
    z_code = train.metadata.category_maps["c"].index("z")

    guarded = RepLeafRegressor(n_estimators=5, num_leaves=4, min_samples_leaf=3,
                               random_state=42)  # min_data_per_group=100 default
    guarded.fit(train)
    assert all(z_code not in s for s in left_sets(guarded))

    relaxed = RepLeafRegressor(n_estimators=5, num_leaves=4, min_samples_leaf=3,
                               min_data_per_group=1, cat_smooth=0.0, random_state=42)
    relaxed.fit(train)
    assert any(z_code in s for s in left_sets(relaxed))


def test_max_cat_threshold_caps_subset_bidirectionally():
    """High group = 7 categories, low group = 3. With max_cat_threshold=3 the
    prefix scan from the low end still isolates the 3-category side, so the
    split survives the cap with the small side on the left."""
    rng = np.random.default_rng(19)
    n = 2000
    cat = rng.integers(0, 10, n).astype(str)
    low = np.isin(cat, ["0", "1", "2"])
    y = np.where(low, -5.0, 5.0) + rng.normal(0, 0.2, n)
    df = pd.DataFrame({"c": cat, "x": rng.normal(size=n)})

    model = RepLeafRegressor(
        n_estimators=1, learning_rate=1.0, num_leaves=2, min_samples_leaf=10,
        leaf_model="constant", max_cat_threshold=3, min_data_per_group=1,
        random_state=42,
    )
    train = RepLeafDataset(df, y, categorical_features=["c"])
    model.fit(train)
    tree = model.booster_.trees_[0]
    cats = [c for c in tree.left_categories if c is not None]
    assert len(cats) == 1 and len(cats[0]) <= 3
    pred = model.predict(df)
    assert float(np.sqrt(np.mean((pred - y) ** 2))) < 0.5


def test_classifier_with_categorical_splits():
    rng = np.random.default_rng(13)
    n = 800
    cat = rng.choice(list("abcde"), size=n)
    logit = np.where(np.isin(cat, ["b", "e"]), 2.0, -2.0) + rng.normal(0, 0.5, n)
    y = (logit > 0).astype(int)
    df = pd.DataFrame({"c": cat, "x": rng.normal(size=n)})
    model = RepLeafClassifier(
        n_estimators=20, num_leaves=4, min_samples_leaf=10, random_state=42
    )
    model.fit(RepLeafDataset(df, y, categorical_features=["c"]))
    acc = (model.predict(df) == y).mean()
    assert acc > 0.9


def test_numeric_ndarray_predict_on_categorical_model_raises():
    """A numeric ndarray cannot carry category labels, so predicting with one
    on a categorical model must raise rather than silently route every row
    through the missing branch (Phase 28b)."""
    import pytest

    df, y = _subset_frame(n=300)
    model = RepLeafRegressor(
        n_estimators=5, num_leaves=4, min_samples_leaf=10,
        leaf_model="constant", random_state=42,
    )
    model.fit(RepLeafDataset(df, y, categorical_features=["c"]))

    X_numeric = np.zeros((4, df.shape[1]), dtype=float)
    with pytest.raises(ValueError, match="categorical features"):
        model.predict(X_numeric)

    # The supported categorical inputs still predict fine.
    pred_df = model.predict(df)
    pred_ds = model.predict(RepLeafDataset(df, metadata=model.metadata_))
    np.testing.assert_allclose(pred_ds, pred_df)


def test_numeric_ndarray_predict_on_numeric_model_still_works():
    """Models without categorical features keep accepting numeric ndarrays."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] * 2 + rng.normal(0, 0.1, 200)
    model = RepLeafRegressor(
        n_estimators=5, num_leaves=4, leaf_model="constant", random_state=42
    ).fit(X, y)
    pred = model.predict(rng.normal(size=(10, 3)))
    assert pred.shape == (10,)


def _four_levels(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 4, n)
    X = pd.DataFrame({"c": pd.Categorical(c), "x": rng.normal(size=n)})
    return X, c, np.array([0.0, 1.0, 2.0, 3.0])[c] + 0.1 * rng.normal(size=n)


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_category_of_weight_zero_without_smoothing(backend):
    """0 / 0 has no place in the order of the categories: Rust used to panic."""
    X, c, y = _four_levels()
    params = dict(n_estimators=40, leaf_model="constant", l2_leaf=0.0, split_backend=backend)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = RepLeafRegressor(cat_smooth=0.0, **params).fit(
            X, y, sample_weight=np.where(c == 2, 0.0, 1.0)
        )
    used = c != 2
    assert np.sqrt(np.mean((model.predict(X)[used] - y[used]) ** 2)) < 0.3


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_max_cat_threshold_zero_means_no_categorical_split(backend):
    X, c, y = _four_levels()
    model = RepLeafRegressor(
        n_estimators=5, leaf_model="constant", max_cat_threshold=0, split_backend=backend
    ).fit(X, y)
    same_x = pd.DataFrame({"c": pd.Categorical([0, 1, 2, 3]), "x": np.zeros(4)})
    assert np.ptp(model.predict(same_x)) == 0


@pytest.mark.parametrize(
    "train, later",
    [
        ([True, False], [1, 0]),
        ([True, False], [1.0, 0.0]),
        (["1", "2"], [1.0, 2.0]),
        ([1.0, 2.0], [1, 2]),
    ],
)
def test_categories_spelled_differently_when_predicting_are_reported(train, later):
    X, _, _ = _four_levels()
    pick = np.arange(len(X)) % 2
    X["c"] = pd.Series(train, dtype=object).to_numpy()[pick]
    model = RepLeafRegressor(n_estimators=5, leaf_model="constant").fit(X, pick.astype(float))
    with pytest.warns(UserWarning, match="'c'.*spelled differently"):
        model.predict(pd.DataFrame({"c": later, "x": [0.0, 0.0]}))


def test_new_and_missing_categories_are_not_reported():
    X, _, y = _four_levels()
    X["c"] = np.where(X["x"] > 0, "a", "b")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = RepLeafRegressor(n_estimators=5, leaf_model="constant").fit(X, y)
        model.predict(pd.DataFrame({"c": ["a", "z", None, "7"], "x": np.zeros(4)}))
