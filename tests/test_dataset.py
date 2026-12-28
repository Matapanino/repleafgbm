"""Tests for RepLeafDataset and feature preprocessing."""

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafRegressor
from repleafgbm.data import RepLeafDataset


def _make_df():
    return pd.DataFrame(
        {
            "num1": [1.0, 2.0, 3.0, 4.0],
            "num2": [0.5, np.nan, 1.5, 2.0],
            "cat1": ["a", "b", "a", None],
        }
    )


def test_dataframe_with_categoricals():
    df = _make_df()
    ds = RepLeafDataset(df, y=[1.0, 2.0, 3.0, 4.0], categorical_features=["cat1"])
    assert ds.n_rows == 4
    assert ds.n_features == 3
    assert ds.metadata.categorical_features == ["cat1"]
    assert ds.metadata.numerical_features == ["num1", "num2"]

    X_raw = ds.get_raw_features()
    assert X_raw.dtype == np.float64
    # "a" -> 0, "b" -> 1 (sorted), missing -> NaN
    cat_col = X_raw[:, ds.feature_names.index("cat1")]
    assert cat_col[0] == 0.0 and cat_col[1] == 1.0 and cat_col[2] == 0.0
    assert np.isnan(cat_col[3])


def test_categorical_autodetection():
    df = _make_df()
    ds = RepLeafDataset(df)
    assert ds.metadata.categorical_features == ["cat1"]


def test_unseen_category_becomes_nan():
    df = _make_df()
    ds = RepLeafDataset(df, categorical_features=["cat1"])
    df_new = _make_df()
    df_new.loc[0, "cat1"] = "unseen"
    ds_new = RepLeafDataset(df_new, metadata=ds.metadata)
    cat_col = ds_new.get_raw_features()[:, ds.feature_names.index("cat1")]
    assert np.isnan(cat_col[0])


def test_numpy_input():
    X = np.arange(12, dtype=float).reshape(4, 3)
    ds = RepLeafDataset(X, y=np.arange(4))
    assert ds.feature_names == ["f0", "f1", "f2"]
    assert ds.metadata.categorical_features == []
    np.testing.assert_array_equal(ds.get_raw_features(), X)


def test_numerical_view_excludes_categoricals():
    df = _make_df()
    ds = RepLeafDataset(df, categorical_features=["cat1"])
    assert ds.get_numerical_features().shape == (4, 2)


def test_pandas_categorical_declared_order_preserved():
    df = _make_df()
    # Declared order "b" < "a", plus "c" declared but never observed.
    df["cat1"] = pd.Categorical(df["cat1"], categories=["b", "a", "c"])
    ds = RepLeafDataset(df)
    assert ds.metadata.category_maps["cat1"] == ["b", "a", "c"]
    cat_col = ds.get_raw_features()[:, ds.feature_names.index("cat1")]
    # "a" -> 1, "b" -> 0 (declared order, not sorted), missing -> NaN
    assert cat_col[0] == 1.0 and cat_col[1] == 0.0 and cat_col[2] == 1.0
    assert np.isnan(cat_col[3])

    # The declared-but-unobserved category has a stable code at predict time.
    df_new = _make_df()
    df_new.loc[0, "cat1"] = "c"
    ds_new = RepLeafDataset(df_new, metadata=ds.metadata)
    assert ds_new.get_raw_features()[0, ds.feature_names.index("cat1")] == 2.0


@pytest.mark.parametrize("categories", [
    np.arange(3),
    pd.Index([2, 1, 0], dtype="Int64"),
    pd.date_range("2020-01-01", periods=3),
    pd.IntervalIndex.from_breaks([0, 1, 2, 3]),
])
def test_missing_categorical_training_rows_keep_declared_labels(categories):
    codes = [1, -1, 0, 1]  # The last category is declared but never observed.
    labels = [str(c) for c in categories]
    X = pd.DataFrame({"c": pd.Categorical.from_codes(codes, categories)})
    text = pd.DataFrame({"c": pd.Categorical.from_codes(codes, labels)})
    train = RepLeafDataset(X)
    assert train.metadata.category_maps["c"] == labels
    np.testing.assert_array_equal(train.get_raw_features(), RepLeafDataset(text).get_raw_features())
    np.testing.assert_array_equal(train.get_raw_features()[:, 0], [1, np.nan, 0, 1])


def test_missing_categorical_validation_rows():
    y = np.tile([0, 1], 120)
    X = pd.DataFrame({"c": pd.Categorical(y)})
    valid = pd.DataFrame({"c": pd.Categorical([1, 0, None])})
    text = pd.DataFrame({"c": ["1", "0", None]})
    target = [1, 0, 0]
    model = RepLeafRegressor(n_estimators=3, leaf_model="constant").fit(
        X, y, eval_set=[(valid, target), (text, target)]
    )
    assert np.ptp(model.predict(X)) > 0
    assert model.evals_result_["valid_0"] == model.evals_result_["valid_1"]


def test_missing_categorical_predict_rows(tmp_path):
    y = np.tile([0, 1], 120)
    X = pd.DataFrame({"c": pd.Categorical(y, categories=[0, 1, 2])})
    model = RepLeafRegressor(n_estimators=3, leaf_model="constant").fit(X, y)
    # Order differs, 2 was declared but unused, and 3 is unseen.
    later = pd.DataFrame({"c": pd.Categorical([1, 0, 2, 3, None], categories=[3, 2, 1, 0])})
    encoded = RepLeafDataset(later, metadata=model.metadata_).get_raw_features()
    np.testing.assert_array_equal(encoded[:, 0], [1, 0, 2, np.nan, np.nan])
    expected = model.predict(pd.DataFrame({"c": ["1", "0", "2", "3", None]}))
    assert expected[0] != expected[1]
    np.testing.assert_array_equal(model.predict(later), expected)
    model.save_model(tmp_path / "model")
    loaded = RepLeafRegressor.load_model(tmp_path / "model")
    np.testing.assert_array_equal(loaded.predict(later), expected)


def test_missing_categorical_frequency_keys():
    X = pd.DataFrame({"c": pd.Categorical([1, 1, 0, None])})
    train = RepLeafDataset(X, frequency_encoded_features=["c"])
    assert train.metadata.frequency_maps["c"] == {"1": 0.5, "0": 0.25}
    np.testing.assert_array_equal(train.get_raw_features()[:, 0], [0.5, 0.5, 0.25, np.nan])
    later = pd.DataFrame({"c": pd.Categorical([0, 1, 2])})
    encoded = RepLeafDataset(later, metadata=train.metadata).get_raw_features()
    np.testing.assert_array_equal(encoded[:, 0], [0.25, 0.5, 0.0])


def test_frequency_keys_of_an_older_model_warn():
    # 1.15.0 stored "1.0" for the integer label 1 when a row was missing.
    X = pd.DataFrame({"c": pd.Categorical([1, 1, 0, None])})
    metadata = RepLeafDataset(X, frequency_encoded_features=["c"]).metadata
    metadata.frequency_maps["c"] = {"1.0": 0.5, "0.0": 0.25}
    with pytest.warns(UserWarning, match="same number spelled differently"):
        RepLeafDataset(X, metadata=metadata)


def test_frequency_encoding():
    df = pd.DataFrame(
        {
            "num1": [1.0, 2.0, 3.0, 4.0],
            "city": ["tokyo", "tokyo", "osaka", None],
        }
    )
    ds = RepLeafDataset(df, frequency_encoded_features=["city"])
    # Frequency-encoded columns are numerical downstream.
    assert ds.metadata.categorical_features == []
    assert "city" in ds.metadata.numerical_features
    assert ds.get_numerical_features().shape == (4, 2)

    col = ds.get_raw_features()[:, ds.feature_names.index("city")]
    np.testing.assert_allclose(col[:3], [0.5, 0.5, 0.25])
    assert np.isnan(col[3])

    # Unseen category -> 0.0 (zero training frequency), missing stays NaN.
    df_new = df.copy()
    df_new.loc[0, "city"] = "kyoto"
    ds_new = RepLeafDataset(df_new, metadata=ds.metadata)
    col_new = ds_new.get_raw_features()[:, ds.feature_names.index("city")]
    assert col_new[0] == 0.0


def test_frequency_encoding_roundtrips_metadata():
    from repleafgbm.data.metadata import FeatureMetadata

    df = pd.DataFrame({"num1": [1.0, 2.0], "city": ["a", "b"]})
    ds = RepLeafDataset(df, frequency_encoded_features=["city"])
    restored = FeatureMetadata.from_dict(ds.metadata.to_dict())
    assert restored.frequency_maps == ds.metadata.frequency_maps


def test_frequency_and_categorical_overlap_rejected():
    df = pd.DataFrame({"city": ["a", "b"]})
    with pytest.raises(ValueError, match="both categorical"):
        RepLeafDataset(
            df, categorical_features=["city"], frequency_encoded_features=["city"]
        )


def test_uncastable_numerical_column_message():
    df = pd.DataFrame({"num1": [1.0, 2.0], "messy": ["1.5", "oops"]})
    with pytest.raises(ValueError, match="messy.*categorical_features"):
        RepLeafDataset(df, numerical_features=["num1", "messy"], categorical_features=[])


def test_high_cardinality_warning():
    df = pd.DataFrame({"id": [f"u{i}" for i in range(300)]})
    with pytest.warns(UserWarning, match="300 categories"):
        RepLeafDataset(df)


def test_y_length_mismatch_raises():
    with pytest.raises(ValueError, match="rows"):
        RepLeafDataset(np.zeros((4, 2)), y=[1.0, 2.0])


def test_embedding_cache():
    from repleafgbm.encoders import make_encoder

    X = np.random.default_rng(0).normal(size=(20, 3))
    ds = RepLeafDataset(X)
    enc = make_encoder("identity").fit(ds.get_numerical_features())
    Z1 = ds.get_embeddings(enc)
    Z2 = ds.get_embeddings(enc)
    assert Z1 is Z2  # cached


def test_embedding_cache_invalidated_on_encoder_switch():
    from repleafgbm.encoders import make_encoder

    X = np.random.default_rng(0).normal(size=(20, 3))
    ds = RepLeafDataset(X)
    enc_id = make_encoder("identity").fit(ds.get_numerical_features())
    enc_plr = make_encoder("plr", n_bins=4).fit(ds.get_numerical_features())

    Z_id = ds.get_embeddings(enc_id)
    Z_plr = ds.get_embeddings(enc_plr)  # different encoder -> recompute
    assert Z_plr.shape == (20, 3 * (4 + 1))  # n_bins + linear term per feature
    # Switching back recomputes correctly instead of serving a stale entry.
    np.testing.assert_allclose(ds.get_embeddings(enc_id), Z_id)


@pytest.mark.parametrize("objective", ["huber", "quantile"])
def test_fit_leaves_the_target_of_the_dataset_alone(objective):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = 100.0 + 20.0 * X[:, 0] + rng.normal(size=300)
    train = RepLeafDataset(X, y)
    make = lambda: RepLeafRegressor(objective=objective, n_estimators=10)  # noqa: E731

    first = make().fit(train).predict(X)
    np.testing.assert_array_equal(train.y, y)
    # A second fit on the same dataset used to learn the standardized target.
    np.testing.assert_array_equal(make().fit(train).predict(X), first)


def test_fit_scores_the_training_dataset_on_its_own_scale():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = 100.0 + 20.0 * X[:, 0] + rng.normal(size=300)
    train = RepLeafDataset(X, y)
    params = dict(objective="huber", n_estimators=5)

    as_dataset = RepLeafRegressor(**params).fit(train, eval_set=[train])
    as_arrays = RepLeafRegressor(**params).fit(X, y, eval_set=[(X, y)])
    np.testing.assert_allclose(
        as_dataset.evals_result_["valid_0"]["rmse"],
        as_arrays.evals_result_["valid_0"]["rmse"],
    )


def test_fit_leaves_the_weights_of_the_dataset_alone():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] + rng.normal(size=200)
    train = RepLeafDataset(X, y)

    plain = RepLeafRegressor(n_estimators=5).fit(train).predict(X)
    RepLeafRegressor(n_estimators=5).fit(train, sample_weight=1.0 + np.arange(200))
    assert train.sample_weight is None
    np.testing.assert_array_equal(
        RepLeafRegressor(n_estimators=5).fit(train).predict(X), plain
    )


@pytest.mark.parametrize("encoder", ["identity", "plr", "periodic", "cross"])
def test_an_infinite_value_in_a_frame_does_not_spoil_the_other_rows(encoder):
    """Trees route it like any large number; for the leaves it counts as missing."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    y = df["a"].to_numpy()
    clean = RepLeafRegressor(n_estimators=20, encoder=encoder).fit(df, y)
    df.loc[7, "b"], df.loc[8, "c"] = np.inf, -np.inf
    model = RepLeafRegressor(n_estimators=20, encoder=encoder).fit(df, y)
    assert np.isfinite(model.predict(df)).all() and np.isfinite(clean.predict(df)).all()
    assert model.score(df, y) > 0.8
    assert np.isinf(RepLeafDataset(df).get_raw_features()).sum() == 2


def test_wide_frames_do_not_look_up_all_labels_for_every_column():
    calls = []

    class Label(str):
        def __str__(self):
            calls.append(1)
            return str.__str__(self)

        __hash__ = str.__hash__

    df = pd.DataFrame(np.zeros((3, 40)))
    df.columns = pd.Index([Label(f"g{i}") for i in range(40)], dtype=object)
    RepLeafDataset(df)
    assert 40 <= len(calls) <= 12 * 40  # it was more than 40 * 40


def test_category_mapping_once_per_label(monkeypatch):
    from repleafgbm.data import preprocessing as prep

    train = pd.DataFrame({"x": pd.Categorical([2, 1, None], categories=[2, 1, 3])})
    meta = prep.infer_metadata(train)
    values = pd.Categorical([1, None, 3, 2, 4] * 20, categories=[4, 3, 1, 2])
    probe = pd.DataFrame({"x": values})
    missing = prep._is_missing
    seen = []

    def check(value):
        seen.append(value)
        return missing(value)

    monkeypatch.setattr(prep, "_is_missing", check)
    got = prep.encode_features(probe, meta)
    np.testing.assert_array_equal(got[:, 0], [1., np.nan, 2., 0., np.nan] * 20)
    assert len(seen) < len(probe)
