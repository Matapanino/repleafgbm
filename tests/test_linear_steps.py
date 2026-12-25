"""``linear_steps``: small straight-line steps taken before each tree."""

from __future__ import annotations

import json
import pickle
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafClassifier, RepLeafRegressor
from repleafgbm.backends import make_split_backend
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
    with pytest.raises(NotImplementedError, match="linear_steps=0"):
        RepLeafClassifier(**KW, **ROWS, linear_steps=5).fit(X, np.arange(200) % 3)
    with pytest.raises(NotImplementedError, match="linear_steps=0"):
        RepLeafRegressor(**KW, **ROWS, linear_steps=5).fit(X, np.column_stack([y, -y]))


# ------------------------------------------------------------------ found by review


def _skewed(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.floor(4 * rng.lognormal(size=(n, 4)))  # three quarters of the rows in a few of the bins
    truth = (X > np.median(X, axis=0)).sum(1).astype(float)
    return X, truth, truth + 0.3 * rng.normal(size=n)


def test_a_step_inside_the_crowded_bins_of_a_skewed_column_is_left_to_the_trees():
    X, _, y = _skewed()
    terms = LinearTerms()
    _steps(X, n_steps=20, rate=0.1, l2=1.0).step(0, -y, np.ones(4000), np.arange(3200), terms)
    assert terms.n_terms == 0


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_uneven_weights_do_not_hide_a_line(sigma):
    taken = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        X, w = rng.normal(size=(1000, 1)), rng.lognormal(0.0, sigma, 1000)
        y = 0.3 * X[:, 0] + rng.normal(size=1000)
        terms = LinearTerms()
        _steps(X, l2=1.0).step(0, -w * y, w, np.arange(800), terms)
        taken += terms.n_terms
    assert taken >= (28 if sigma == 1.0 else 14)


def test_refused_columns_do_not_use_up_the_steps():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 13))
    y = 1.5 * np.abs(X[:, :12] + 0.5).sum(1) + 0.4 * X[:, 12] + 0.1 * rng.normal(size=3000)
    terms = LinearTerms()
    _steps(X, l2=1.0).step(0, -y, np.ones(3000), np.arange(2400), terms)
    assert terms.n_terms == 1  # several bent columns promise more and are refused first


def test_quantile_loss_is_refused():
    X, y = _data()
    with pytest.raises(NotImplementedError, match="quantile.*linear_steps=0"):
        RepLeafRegressor(objective="quantile", linear_steps=5, **ROWS, **KW).fit(X, y)


def _reference(X, y, h, inside, n_steps, rate, l2):
    """The whole round written out row by row, with nothing kept between two steps."""
    n, m = X.shape
    X_bin = np.column_stack([np.unique(X[:, j], return_inverse=True)[1] for j in range(m)])
    lines = []
    for j in range(m):
        z = np.clip((X[:, j] - X[:, j].mean()) / X[:, j].std(), -5, 5)
        count = np.bincount(X_bin[:, j])
        share = (np.cumsum(count) - count / 2) / n
        lines.append((j, 0, z))
        lines.append((j, 1, np.array([NormalDist().inv_cdf(p) for p in share])[X_bin[:, j]]))
    lines.sort(key=lambda line: line[1])
    F, noise, dead, first = np.zeros(n), None, set(), None
    w = h * inside
    path = []
    while len(path) < n_steps:
        g = h * (F - y)
        noise = (g**2).sum() / h.sum() if noise is None else noise
        found = []
        for key, (j, _, s) in enumerate(lines):
            c = s - (w @ s) / w.sum()
            product, size = (g * inside) @ c, w @ c**2 + l2
            found.append((product**2 / size, -key, -product / size, c, j))
        if first is None:
            first = {-f[1] for f in sorted(found, key=lambda f: (-f[0], -f[1]))[:32]}
        alive = [f for f in found if -f[1] in first - dead]
        if not alive:
            break
        gain, key, slope, c, j = max(alive, key=lambda f: (f[0], f[1]))
        d = slope * c
        out = ~inside
        count = np.bincount(X_bin[:, j])
        group = np.floor(8 * (np.cumsum(count) - count / 2) / n)[X_bin[:, j]]
        parts = [group == k for k in np.unique(group[inside])]
        explained = sum((g * inside)[p].sum() ** 2 / w[p].sum() for p in parts)
        explained -= (g * inside).sum() ** 2 / w.sum() + (len(parts) - 1) * noise
        if gain - noise < 0.85 * explained or (g[out] @ d[out] + 0.5 * h[out] @ d[out] ** 2) >= 0:
            dead.add(-key)
            continue
        F = F + rate * d
        path.append((j, -key >= m))
    return F, path


@pytest.mark.parametrize("l2, column", [(0.0, 0), (50.0, 1)])
def test_the_penalty_counts_when_columns_are_compared(l2, column):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1250, 2))
    X[rng.permutation(1250)[62:], 0] = np.nan  # a strong line that few rows speak for
    y = 1.6 * np.nan_to_num(X[:, 0]) + 0.3 * X[:, 1]
    terms = LinearTerms()
    _steps(X, l2=l2).step(0, -y, np.ones(1250), np.arange(1000), terms)
    assert terms.feature == [column]


@pytest.mark.parametrize("seed, l2", [(0, 4.0), (1, 0.0), (2, 12.0), (3, 30.0)])
def test_a_round_equals_the_written_out_reference(seed, l2):
    rng = np.random.default_rng(seed)
    n, m = 400, 24  # 48 candidates, more than the 32 that are kept
    X = np.round(rng.normal(size=(n, m)), 1)
    X[:, 3] = np.floor(3 * rng.lognormal(size=n))
    y = X[:, :8] @ rng.normal(size=8) + np.abs(X[:, 9]) + 0.3 * rng.normal(size=n)
    h = rng.uniform(0.2, 2.0, n)
    inside = rng.permutation(n) < 320
    F, path = _reference(X, y, h, inside, 12, 0.3, l2)
    terms = LinearTerms()
    rows = np.flatnonzero(inside)
    move = _steps(X, n_steps=12, rate=0.3, l2=l2).step(0, -h * y, h, rows, terms)
    assert len(path) > 3 and terms.feature == [j for j, _ in path]
    assert [bool(k) for k in terms.kind] == [k for _, k in path]
    np.testing.assert_allclose(move, F, atol=1e-9)


def test_the_tree_is_grown_on_what_the_lines_left():
    """Tree and lines must not explain the same thing twice, and both must see the weights."""
    X, y = _data()
    w = np.random.default_rng(1).uniform(0.1, 3.0, len(y))
    m = RepLeafRegressor(linear_steps=20, **ROWS, **{**KW, "n_estimators": 1}, learning_rate=1.0)
    m.fit(X, y, sample_weight=w)
    line = m.booster_.linear_terms_.predict(X, 1)
    residual = y - np.average(y, weights=w) - line
    tree = m.predict(X) - np.average(y, weights=w) - line
    # Newton leaves: in every leaf the tree step is the shrunken weighted mean residual.
    from repleafgbm.core.sampling import TreeSampler

    rows = TreeSampler(len(y), 4, 0.8, 1, 1.0, 42).rows(0)
    for value in np.unique(np.round(tree, 9)):
        leaf = np.intersect1d(np.flatnonzero(np.abs(tree - value) < 1e-8), rows)
        assert value == pytest.approx(w[leaf] @ residual[leaf] / (w[leaf].sum() + 1.0), abs=1e-8)


def test_leaf_only_and_categorical_columns_get_no_line_and_the_right_columns_do():
    X, y = _data()
    frame = pd.DataFrame(X, columns=list("abcd"))
    frame.insert(0, "only_leaf", X[:, 0] + X[:, 1])
    frame.insert(1, "kind", np.where(X[:, 3] > 0, "u", "v"))
    kw = {**KW, **ROWS, "leaf_model": "embedded_linear"}
    m = RepLeafRegressor(linear_steps=20, leaf_only_features=["only_leaf"], **kw).fit(frame, y)
    names = np.asarray(m.routing_feature_names_)
    used = {str(names[f]) for f in m.booster_.linear_terms_.feature}
    assert {"a", "b"} <= used <= {"a", "b", "c", "d"}


def test_settings_survive_loading_and_max_bins_is_used(tmp_path):
    X, y = _data()
    m = RepLeafRegressor(linear_steps=7, max_bins=16, **ROWS, **KW).fit(X, y)
    assert max(len(t) for t in m.booster_.linear_terms_.thresholds.values()) == 15
    m.save_model(tmp_path / "m")
    assert RepLeafRegressor.load_model(tmp_path / "m").linear_steps == 7


def test_a_booster_pickled_before_lines_existed_still_predicts():
    X, y = _data()
    m = RepLeafRegressor(**KW).fit(X, y)
    expected = m.predict(X)
    del m.booster_.__dict__["linear_terms_"]
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(X), expected)


def test_the_bins_of_the_lines_are_held_once():
    """Rows of bins for the kernel and columns of bins for the steps are one array."""
    X, y = _data()
    for name in ("numpy", "auto"):
        steps = LinearSteps(X, np.arange(4), 5, 0.1, 1.0, backend=make_split_backend(name))
        steps.step(0, -y, np.ones(len(y)), np.arange(600), LinearTerms())
        assert np.shares_memory(steps._binned, steps._codes)
        kernel_copy = getattr(steps._backend, "_binned_fmajor", None)
        assert kernel_copy is None or np.shares_memory(kernel_copy, steps._codes)


@pytest.mark.parametrize("columns", ["bent", "categorical"])
def test_a_model_without_a_single_line_keeps_the_older_format(columns, tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=800)
    y = np.abs(x)  # no straight part, so every line is refused
    names = pd.Categorical(np.digitize(x, [-1.0, 0.0, 1.0]).astype(str))
    X = pd.DataFrame({"x": x} if columns == "bent" else {"c": names})
    m = RepLeafRegressor(**{**KW, "n_estimators": 3}, **ROWS, linear_steps=5).fit(X, y)
    assert m.booster_.linear_terms_.n_terms == 0
    m.save_model(tmp_path / "m")
    assert _version(tmp_path / "m") == 3
    assert not (tmp_path / "m/linear_terms.npz").exists()
    assert "linear_terms" not in (tmp_path / "m/tree_ensemble.json").read_text()
    loaded = RepLeafRegressor.load_model(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict(X), m.predict(X))


def test_repeated_predictions_sum_the_lines_once(monkeypatch):
    X, y = _data()
    m = RepLeafRegressor(**KW, **ROWS, linear_steps=10).fit(X, y)
    terms, n = m.booster_.linear_terms_, m.booster_.n_trees
    fresh = {k: LinearTerms.from_arrays(terms.to_arrays()).predict(X, k) for k in (5, n)}
    calls, tables = [], LinearTerms.tables

    def count(self, first, last):
        calls.append((first, last))
        return tables(self, first, last)

    monkeypatch.setattr(LinearTerms, "tables", count)
    for _ in range(3):
        np.testing.assert_array_equal(terms.predict(X[:1], n), fresh[n][:1])
    assert calls == [(0, n)]
    # Another number of rounds, and a term added later, give other sums.
    np.testing.assert_array_equal(terms.predict(X, 5), fresh[5])
    np.testing.assert_array_equal(terms.predict(X, n), fresh[n])
    terms.add(n - 1, terms.feature[0], terms.kind[0], 1.0, 0.0)
    assert not np.array_equal(terms.predict(X, n), fresh[n])
