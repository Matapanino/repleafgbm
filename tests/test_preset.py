"""A preset expands to ordinary estimator parameters."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

from repleafgbm import RepLeafClassifier, RepLeafRegressor, RepLeafSurvival

STRONG = dict(
    leaf_model="constant", grow_policy="oblivious", max_depth=6, num_leaves=64,
    min_samples_leaf=1, subsample=0.8, subsample_freq=1, level_cat_subsets=True,
    min_data_per_group=10, split_pairs=1.0,
)


@pytest.mark.parametrize("cls", [RepLeafRegressor, RepLeafClassifier])
def test_plain_parameters_and_independent_calls(cls):
    defaults = cls().get_params()
    model = cls.from_preset("strong", max_depth=-1, n_estimators=7)
    assert type(model) is cls
    assert not hasattr(model, "booster_")
    assert model.get_params() == dict(defaults | STRONG, max_depth=-1, n_estimators=7)
    model.set_params(subsample=1.0)
    assert cls.from_preset("strong").get_params() == defaults | STRONG
    assert cls().get_params() == defaults


def test_invalid_arguments():
    with pytest.raises(ValueError, match="strong"):
        RepLeafRegressor.from_preset("unknown")
    with pytest.raises(TypeError, match="bad_keyword"):
        RepLeafRegressor.from_preset("strong", bad_keyword=True)


def test_clone_and_grid_search(regression_data):
    model = RepLeafRegressor.from_preset("strong", n_estimators=3)
    assert clone(model).get_params() == model.get_params()
    search = GridSearchCV(model, {"max_depth": [2, 3]}, cv=2, error_score="raise")
    X, y, _, _ = regression_data
    search.fit(X, y)
    assert search.best_estimator_.get_params() == model.get_params() | search.best_params_


@pytest.mark.parametrize("classes", [None, 2, 3])
def test_matches_explicit_fit_and_round_trip(classes, tmp_path):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    X["kind"] = pd.Categorical(rng.integers(0, 5, len(X)))
    y = X["a"].to_numpy() + (X["kind"] == 2).to_numpy()
    X.loc[::9, "b"] = np.nan
    X.loc[::13, "kind"] = np.nan
    cls = RepLeafRegressor
    if classes:
        cls = RepLeafClassifier
        y = np.digitize(y, np.quantile(y, np.arange(1, classes) / classes))

    expected = cls(**STRONG, n_estimators=5).fit(X, y)
    model = cls.from_preset("strong", n_estimators=5).fit(X, y)
    model.save_model(tmp_path / "model")
    for actual in (model, cls.load_model(tmp_path / "model")):
        assert type(actual) is cls
        assert [t.to_dict() for t in actual.booster_.trees_] == [
            t.to_dict() for t in expected.booster_.trees_
        ]
        np.testing.assert_array_equal(actual.predict(X), expected.predict(X))
        if classes:
            np.testing.assert_array_equal(actual.predict_proba(X), expected.predict_proba(X))


def test_survival_model_has_no_preset():
    with pytest.raises(NotImplementedError, match="RepLeafSurvival has no presets"):
        RepLeafSurvival.from_preset("strong")
