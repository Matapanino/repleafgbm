"""``linear_steps``: small straight-line steps taken before each tree."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafClassifier, RepLeafRegressor
from repleafgbm.core.linear_terms import LinearSteps, LinearTerms
from repleafgbm.core.serialization import FORMAT_VERSION

KW = dict(n_estimators=60, num_leaves=8, leaf_model="constant", min_samples_leaf=5)
ROWS = dict(subsample=0.8, subsample_freq=1)


def _data(n=800, seed=0, task="regression"):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 2.0 * X[:, 0] - X[:, 1] + (X[:, 2] > 0) + 0.1 * rng.normal(size=n)
    return X, y if task == "regression" else (y > 0.5).astype(int)


def _rmse(model, X, y):
    return float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))


def _version(path):
    return json.loads((path / "model_config.json").read_text())["format_version"]


def _steps(X, n_steps=1, rate=1.0, l2=0.0, features=None):
    features = np.arange(X.shape[1]) if features is None else features
    return LinearSteps(X, features, n_steps=n_steps, rate=rate, l2=l2)


# ------------------------------------------------------------------ the step


@pytest.mark.parametrize("weighted", [False, True])
def test_one_full_step_is_the_least_squares_line_of_the_best_column(weighted):
    rng = np.random.default_rng(0)
    X = np.round(rng.normal(size=(300, 3)), 2)  # under 256 values a column: a bin is a value
    y = 1.5 * X[:, 1] + 0.2 * rng.normal(size=300)
    w = rng.uniform(0.5, 2.0, 300) if weighted else np.ones(300)
    inside = np.arange(300) < 240
    terms = LinearTerms()
    move = _steps(X).step(0, -w * y, w, np.flatnonzero(inside), terms)
    # A line in x, by the closed form on the rows of the sample (no value is beyond the cut).
    A = np.column_stack([np.ones(240), X[inside, 1]])
    u = w[inside]
    target = y[inside] - np.average(y[inside], weights=u)
    coef = np.linalg.solve(A.T @ (u[:, None] * A), A.T @ (u * target))
    np.testing.assert_allclose(move, coef[0] + coef[1] * X[:, 1], atol=1e-9)
    assert terms.feature == [1] and terms.n_terms == 1


def test_the_step_is_scaled_by_the_rate_and_leaves_the_mean_of_the_sample_alone():
    X, y = _data()
    rows = np.arange(600)
    full, part = LinearTerms(), LinearTerms()
    a = _steps(X).step(0, -y, np.ones(len(y)), rows, full)
    b = _steps(X, rate=0.05).step(0, -y, np.ones(len(y)), rows, part)
    np.testing.assert_allclose(b, 0.05 * a, atol=1e-12)
    assert abs(a[rows].mean()) < 1e-10


def test_several_steps_lower_the_loss_like_recomputing_everything():
    """The running products give the steps that a fresh start on the new gradient would give."""
    X, y = _data()
    rows, h = np.arange(0, len(y), 2), np.ones(len(y))
    together = _steps(X, n_steps=6, rate=0.3, l2=1.0).step(0, -y, h, rows, LinearTerms())
    f = np.zeros(len(y))
    for _ in range(6):
        f += _steps(X, n_steps=1, rate=0.3, l2=1.0).step(0, f - y, h, rows, LinearTerms())
    np.testing.assert_allclose(together, f, atol=1e-10)


def test_a_bent_or_stepped_effect_is_left_to_the_trees():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 1))
    rows, h = np.arange(1500), np.ones(2000)
    noise = 0.1 * rng.normal(size=2000)
    x = X[:, 0]
    for effect, used in ((x, True), (np.abs(x + 0.3), False), ((x > 1.2).astype(float), False)):
        terms = LinearTerms()
        y = effect + noise
        _steps(X, n_steps=20, rate=0.1, l2=1.0).step(0, y.mean() - y, h, rows, terms)
        assert (terms.n_terms > 0) == used


def test_a_line_that_fails_on_the_rows_outside_the_sample_is_refused():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 1))
    y = np.where(np.arange(400) < 300, X[:, 0], -X[:, 0])
    terms = LinearTerms()
    move = _steps(X, n_steps=5).step(0, -y, np.ones(400), np.arange(300), terms)
    assert terms.n_terms == 0 and not move.any()


@pytest.mark.parametrize("bad", ["constant", "missing", "infinite"])
def test_odd_columns_neither_break_nor_hide_the_good_one(bad):
    X, y = _data()
    X = X[:, :2].copy()
    X[:, 1] = {"constant": 3.0, "missing": np.nan, "infinite": X[:, 1]}[bad]
    if bad == "infinite":
        X[::50, 1] = np.inf
        X[7, 1] = -np.inf
    terms = LinearTerms()
    move = _steps(X, n_steps=8, rate=0.5).step(0, -y, np.ones(len(y)), np.arange(600), terms)
    assert np.isfinite(move).all() and 0 in terms.feature
    assert bad == "infinite" or set(terms.feature) == {0}
    np.testing.assert_allclose(terms.predict(X, 1), move, atol=1e-12)


def test_missing_values_get_the_effect_of_an_average_row_and_far_values_that_of_the_last_bin():
    X, y = _data()
    X[::9, 0] = np.nan
    m = RepLeafRegressor(**KW, **ROWS, linear_steps=10).fit(X, y)
    terms = m.booster_.linear_terms_
    lo, hi = np.nanmin(X[:, 0]), np.nanmax(X[:, 0])
    probe = np.zeros((4, 4))
    probe[:, 0] = [hi, hi + 1e6, lo, -np.inf]
    effect = terms.predict(probe, m.booster_.n_trees)
    assert effect[0] == effect[1] and effect[2] == effect[3] and effect[0] > effect[2]


# ----------------------------------------------------------------- the model


def test_off_by_default_and_identical_to_not_passing_it():
    X, y = _data()
    base = RepLeafRegressor(**KW, **ROWS).fit(X, y)
    off = RepLeafRegressor(**KW, **ROWS, linear_steps=0).fit(X, y)
    np.testing.assert_array_equal(base.predict(X), off.predict(X))
    assert base.booster_.linear_terms_ is None and off.booster_.linear_terms_ is None


@pytest.mark.parametrize("policy", ["leafwise", "oblivious"])
@pytest.mark.parametrize("task", ["regression", "binary"])
def test_lines_help_where_the_effect_is_straight(task, policy):
    X, y = _data(task=task)
    Xt, yt = _data(4000, seed=1, task=task)
    kw = dict(KW, grow_policy=policy, max_depth=3, learning_rate=0.1, **ROWS)
    cls = RepLeafRegressor if task == "regression" else RepLeafClassifier
    plain, lines = cls(**kw).fit(X, y), cls(**kw, linear_steps=20).fit(X, y)
    if task == "regression":
        assert _rmse(lines, Xt, yt) < 0.9 * _rmse(plain, Xt, yt)
    else:
        loss = [-np.log(m.predict_proba(Xt)[np.arange(len(yt)), yt]).mean() for m in (plain, lines)]
        assert loss[1] < 0.95 * loss[0]


@pytest.mark.parametrize("extra", [{}, {"split_pairs": 1.0}, {"leaf_model": "embedded_linear"}])
def test_numpy_and_rust_give_the_same_model(extra):
    pytest.importorskip("repleafgbm_native")
    X, y = _data()
    kw = {**KW, **ROWS, "linear_steps": 10, **extra}
    a, b = (RepLeafRegressor(**kw, split_backend=s).fit(X, y) for s in ("numpy", "rust"))
    assert a.booster_.linear_terms_.feature == b.booster_.linear_terms_.feature
    np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=1e-9)


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_the_scores_kept_while_training_are_the_scores_of_the_model(task):
    X, y = _data(task=task)
    X[::11, 1] = np.nan
    cls = RepLeafRegressor if task == "regression" else RepLeafClassifier
    m = cls(**KW, **ROWS, linear_steps=10).fit(X, y, eval_set=[(X, y)])
    kept = next(iter(next(iter(m.evals_result_.values())).values()))
    b = m.booster_
    for n in (1, 7, b.n_trees):
        raw = b.predict_raw(X, None, n_trees=n)
        if task == "regression":
            loss = np.sqrt(np.mean((raw - y) ** 2))
        else:
            loss = np.mean(np.logaddexp(0, -np.where(y == 1, raw, -raw)))
        assert loss == pytest.approx(kept[n - 1], rel=1e-9)


def test_early_stopping_drops_the_later_lines():
    X, y = _data()
    kw = {**KW, **ROWS, "n_estimators": 400, "learning_rate": 0.3, "early_stopping_rounds": 5}
    m = RepLeafRegressor(**kw, linear_steps=5)
    m.fit(X[:500], y[:500], eval_set=[(X[500:], y[500:])])
    b = m.booster_
    assert b.best_iteration_ < b.n_trees
    best = b.best_iteration_
    np.testing.assert_array_equal(b.predict_raw(X, None), b.predict_raw(X, None, n_trees=best))
    terms = b.linear_terms_
    assert not np.array_equal(terms.predict(X, best), terms.predict(X, b.n_trees))


def test_scaling_the_target_or_the_weights_changes_nothing_else():
    X, y = _data()
    kw = dict(KW, **ROWS, linear_steps=10, l2_leaf=0.0)
    base = RepLeafRegressor(**kw).fit(X, y).predict(X)
    large = RepLeafRegressor(**kw).fit(X, 1024 * y).predict(X)
    np.testing.assert_allclose(large, 1024 * base, rtol=1e-6)
    heavy = RepLeafRegressor(**kw).fit(X, y, sample_weight=np.full(len(y), 8.0)).predict(X)
    np.testing.assert_allclose(heavy, base, rtol=1e-6)


def test_a_robust_loss_keeps_its_scale():
    X, y = _data()
    kw = {**KW, **ROWS, "n_estimators": 200}
    m = RepLeafRegressor(**kw, objective="huber", linear_steps=10).fit(X, 50 * y + 1000)
    assert m.booster_.linear_terms_.n_terms > 0
    assert _rmse(m, X, 50 * y + 1000) < 0.35 * np.std(50 * y)


def test_categorical_columns_get_no_line():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 6, 600)
    df = pd.DataFrame({"c": pd.Categorical([f"k{v}" for v in codes]), "x": rng.normal(size=600)})
    m = RepLeafRegressor(**KW, **ROWS, linear_steps=10).fit(df, codes + df.x)
    assert set(m.booster_.linear_terms_.feature) == {1}


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_save_load_and_pickle_keep_predictions(tmp_path, task):
    X, y = _data(task=task)
    X[::13, 0] = np.nan
    cls = RepLeafRegressor if task == "regression" else RepLeafClassifier
    m = cls(**KW, **ROWS, linear_steps=10, split_pairs=1.0).fit(X, y)
    m.save_model(tmp_path / "m")
    assert _version(tmp_path / "m") == FORMAT_VERSION == 11
    f = (lambda q: q.predict(X)) if task == "regression" else (lambda q: q.predict_proba(X))
    np.testing.assert_array_equal(f(cls.load_model(tmp_path / "m")), f(m))
    np.testing.assert_array_equal(f(pickle.loads(pickle.dumps(m))), f(m))
    (tmp_path / "m/linear_terms.npz").unlink()
    with pytest.raises(FileNotFoundError, match="linear_terms.npz"):
        cls.load_model(tmp_path / "m")


def test_models_without_lines_keep_their_format(tmp_path):
    X, y = _data()
    for extra, version in (({}, 3), ({"split_pairs": 1.0}, 10)):
        RepLeafRegressor(**KW, **ROWS, **extra).fit(X, y).save_model(tmp_path / "m")
        assert _version(tmp_path / "m") == version
        assert not (tmp_path / "m/linear_terms.npz").exists()


@pytest.mark.parametrize("bad", [-1, 1.5, "many", True])
def test_invalid_values_are_rejected(bad):
    X, y = _data(100)
    with pytest.raises(ValueError, match="linear_steps"):
        RepLeafRegressor(**KW, **ROWS, linear_steps=bad).fit(X, y)


def test_unsupported_settings_say_so():
    X, y = _data(200)
    with pytest.raises(ValueError, match="subsample"):
        RepLeafRegressor(**KW, linear_steps=5).fit(X, y)
    with pytest.raises(NotImplementedError, match="linear_steps"):
        RepLeafClassifier(**KW, **ROWS, linear_steps=5).fit(X, np.arange(200) % 3)
    with pytest.raises(NotImplementedError, match="linear_steps"):
        RepLeafRegressor(**KW, **ROWS, linear_steps=5).fit(X, np.column_stack([y, -y]))
