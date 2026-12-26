"""``refit_factor``: train again on the training and the validation rows."""

import weakref

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from repleafgbm import RepLeafClassifier, RepLeafDataset, RepLeafRegressor
from repleafgbm.core.booster import Booster

PARAMS = dict(n_estimators=200, learning_rate=0.3, num_leaves=8, early_stopping_rounds=5)


@pytest.fixture
def rows():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4))
    return X, X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(size=500)


def _assert_same_trees(a, b, X):
    assert len(a.booster_.trees_) == len(b.booster_.trees_)
    np.testing.assert_array_equal(a._predict_raw(X), b._predict_raw(X))


@pytest.mark.parametrize("backend", ["numpy", "rust"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_refit_equals_a_plain_fit_on_all_rows(rows, task, backend):
    if backend == "rust":
        pytest.importorskip("repleafgbm_native")
    X, y = rows
    cls = RepLeafRegressor if task == "regression" else RepLeafClassifier
    if task != "regression":
        y = np.array(["a", "b", "c"])[np.digitize(y, [0.0] if task == "binary" else [-0.5, 0.7])]
    params = {**PARAMS, "split_backend": backend}
    held = (X[300:400], y[300:400])

    stopped = cls(**params).fit(X[:300], y[:300], eval_set=[held])
    model = cls(**params, refit_factor=1.2).fit(X[:300], y[:300], eval_set=[held])

    rounds = round(1.2 * stopped.best_iteration_)
    assert model.best_iteration_ == rounds
    plain = cls(**{**params, "n_estimators": rounds, "early_stopping_rounds": None})
    _assert_same_trees(model, plain.fit(X[:400], y[:400]), X[400:])
    # The curve and the score are those of the training that was stopped.
    assert model.evals_result_ == stopped.evals_result_
    assert model.best_score_ == stopped.best_score_


def test_off_by_default(rows):
    X, y = rows
    held = [(X[300:400], y[300:400])]
    assert RepLeafRegressor().refit_factor is None
    a = RepLeafRegressor(**PARAMS).fit(X[:300], y[:300], eval_set=held)
    b = RepLeafRegressor(**PARAMS, refit_factor=None).fit(X[:300], y[:300], eval_set=held)
    _assert_same_trees(a, b, X)


def test_only_the_first_eval_set_joins_the_training_rows(rows):
    X, y = rows
    first, second = (X[300:400], y[300:400]), (X[400:], y[400:])
    a = RepLeafRegressor(**PARAMS, refit_factor=1.0).fit(X[:300], y[:300], eval_set=[first])
    b = RepLeafRegressor(**PARAMS, refit_factor=1.0).fit(
        X[:300], y[:300], eval_set=[first, second]
    )
    _assert_same_trees(a, b, X)
    assert set(b.evals_result_) == {"valid_0", "valid_1"}


@pytest.mark.parametrize("objective", [None, "huber"])
def test_datasets_give_the_model_of_arrays_and_stay_as_they_are(rows, objective):
    X, y = rows
    train = RepLeafDataset(X[:300], y[:300])
    held = RepLeafDataset(X[300:400], y[300:400], metadata=train.metadata)
    params = dict(PARAMS, refit_factor=1.2, objective=objective)
    a = RepLeafRegressor(**params).fit(X[:300], y[:300], eval_set=[(X[300:400], y[300:400])])
    b = RepLeafRegressor(**params).fit(train, eval_set=[held])
    _assert_same_trees(a, b, X)
    assert train.n_rows == 300 and held.n_rows == 100
    np.testing.assert_array_equal(held.y, y[300:400])


def test_categories_keep_their_meaning(rows):
    X, y = rows
    names = np.array(["x", "y", "z"])[np.arange(500) % 3]
    df = pd.DataFrame({"n": X[:, 0], "c": pd.Categorical(names, categories=["z", "y", "x"])})
    y = y + 3.0 * (names == "x")
    params = dict(PARAMS, min_data_per_group=5)
    model = RepLeafRegressor(**params, refit_factor=1.0).fit(
        df[:300], y[:300], eval_set=[(df[300:400], y[300:400])]
    )
    plain = RepLeafRegressor(
        **{**params, "n_estimators": model.best_iteration_, "early_stopping_rounds": None}
    ).fit(df[:400], y[:400])
    _assert_same_trees(model, plain, df[400:])


def test_weights_must_be_known_for_both_parts(rows):
    X, y = rows
    w = 1.0 + np.arange(500) % 3
    train = RepLeafDataset(X[:300], y[:300])
    held = RepLeafDataset(X[300:400], y[300:400], w[300:400], metadata=train.metadata)
    model = RepLeafRegressor(**PARAMS, refit_factor=1.0).fit(
        train, sample_weight=w[:300], eval_set=[held]
    )
    plain = RepLeafRegressor(
        **{**PARAMS, "n_estimators": model.best_iteration_, "early_stopping_rounds": None}
    ).fit(X[:400], y[:400], sample_weight=w[:400])
    _assert_same_trees(model, plain, X)

    with pytest.raises(ValueError, match="sample_weight"):
        RepLeafRegressor(**PARAMS, refit_factor=1.0).fit(
            X[:300], y[:300], sample_weight=w[:300], eval_set=[(X[300:400], y[300:400])]
        )


def test_multi_output(rows):
    X, y = rows
    Y = np.column_stack([y, -2.0 * X[:, 3]])
    model = RepLeafRegressor(**PARAMS, refit_factor=1.0).fit(
        X[:300], Y[:300], eval_set=[(X[300:400], Y[300:400])]
    )
    plain = RepLeafRegressor(
        **{**PARAMS, "n_estimators": model.best_iteration_, "early_stopping_rounds": None}
    ).fit(X[:400], Y[:400])
    _assert_same_trees(model, plain, X)


def test_save_load_and_clone(rows, tmp_path):
    X, y = rows
    model = RepLeafRegressor(**PARAMS, refit_factor=1.2).fit(
        X[:300], y[:300], eval_set=[(X[300:400], y[300:400])]
    )
    model.save_model(tmp_path / "m")
    loaded = RepLeafRegressor.load_model(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    assert loaded.best_iteration_ == model.best_iteration_
    assert loaded.refit_factor == 1.2 == clone(model).refit_factor
    assert model.early_stopping_rounds == 5 and model.n_estimators == 200


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "auto", True])
def test_rejects_bad_factors(rows, bad):
    X, y = rows
    with pytest.raises(ValueError, match="refit_factor"):
        RepLeafRegressor(**PARAMS, refit_factor=bad).fit(
            X[:300], y[:300], eval_set=[(X[300:400], y[300:400])]
        )


def test_needs_early_stopping(rows):
    X, y = rows
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        RepLeafRegressor(refit_factor=1.2).fit(X, y, eval_set=[(X, y)])


@pytest.mark.parametrize(
    "extra",
    [dict(linear_steps=8), dict(split_pairs=1.0), dict(grow_policy="oblivious", max_depth=4)],
)
def test_refit_keeps_the_experimental_parts(extra):
    """A refit equals one fit on all rows with the final number of rounds."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = 2 * X[:, 0] + (X[:, 1] > X[:, 2]) + rng.normal(size=400) * 0.1
    common = dict(leaf_model="constant", subsample=0.8, subsample_freq=1, random_state=0, **extra)
    m = RepLeafRegressor(n_estimators=60, early_stopping_rounds=5, refit_factor=1.2, **common)
    m.fit(X[:300], y[:300], eval_set=[(X[300:], y[300:])])
    whole = RepLeafRegressor(n_estimators=m.best_iteration_, **common).fit(X, y)
    np.testing.assert_allclose(m.predict(X), whole.predict(X))


def test_the_two_trainings_do_not_hold_each_others_rows(rows, monkeypatch):
    """The rows are joined after the first training, and its own matrix is gone by the second."""
    X, y = rows
    events, first = [], []
    fit, append_rows = Booster.fit, RepLeafDataset.append_rows

    def spy_fit(self, dataset, *args, **kwargs):
        events.append("fit" if not first else f"fit, first rows alive: {first[0]() is not None}")
        first.append(weakref.ref(dataset.get_raw_features()))
        return fit(self, dataset, *args, **kwargs)

    def spy_append(self, other):
        events.append("join")
        return append_rows(self, other)

    monkeypatch.setattr(Booster, "fit", spy_fit)
    monkeypatch.setattr(RepLeafDataset, "append_rows", spy_append)
    model = RepLeafRegressor(**PARAMS, refit_factor=1.0)
    model.fit(X[:300], y[:300], eval_set=[(X[300:400], y[300:400])])
    assert events == ["fit", "join", "fit, first rows alive: False"]

    # What can be refused is refused before the first training, not after it.
    events.clear()
    with pytest.raises(ValueError, match="sample_weight"):
        model.fit(
            X[:300], y[:300], sample_weight=np.ones(300), eval_set=[(X[300:400], y[300:400])]
        )
    assert events == []
