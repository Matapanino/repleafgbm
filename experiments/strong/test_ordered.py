"""Ordered statistics of categorical columns (``ts``) and a ridge that keeps its worth in rows (``l2_rows``)."""
import lab
import numpy as np
import pytest
from arms_k1 import BASE

NTR, NVA, N = 3000, 1500, 6000


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return lab.build(tmp_path_factory.mktemp("lab"))


def _levels(seed=0, k=600):
    r = np.random.default_rng(seed)
    a, b, c = r.integers(0, k, N), r.integers(0, 25, N), r.integers(0, 25, N)
    X = np.column_stack([a, b, c, r.normal(size=N)]).astype(float)
    return r, X, np.array([1, 1, 1, 0], np.uint8)


def test_a_statistic_uses_earlier_rows_only_and_later_rows_use_all():
    key = np.array([0, 1, 0, 0, 1, 0, 1, 2])
    T = np.array([[1.0], [0.0], [0.0], [1.0], [1.0]])
    order = np.array([3, 0, 4, 2, 1])
    prior = np.full((8, 1), 0.5)
    z = lab._ordered(key, T, order, prior, 2.0)
    # row 3 comes first of level 0, then 0, then 2; row 4 first of level 1, then 1
    assert np.allclose(z[:5, 0], [(1 + 1) / 3, (1 + 1) / 3, (2 + 1) / 4, 0.5, 0.5])
    assert np.allclose(z[5:, 0], [(2 + 1) / 5, (1 + 1) / 4, 0.5])


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_labels_after_the_training_rows_are_never_read(task):
    r, X, cat = _levels()
    s = r.normal(size=600)[X[:, 0].astype(int)] + 0.3 * r.normal(size=N)
    y = {"regression": s, "binary": (s > 0) * 1.0, "multiclass": np.digitize(s, [-0.5, 0.5]) * 1.0}[task]
    hidden = np.r_[y[:NTR], np.full(N - NTR, np.nan)]
    one, two = (lab.ordered_statistics(X, v, cat, NTR, task, 3 if task == "multiclass" else 1, 0, 2, 5) for v in (y, hidden))
    assert np.array_equal(one[0], two[0]) and one[1] == two[1]
    assert np.isfinite(one[0]).all() and len(one[0]) == N


def test_columns_that_say_nothing_give_no_statistic():
    r, X, cat = _levels(1)
    new, kind, names = lab.ordered_statistics(X, r.normal(size=N), cat, NTR, "regression", 1, 0, 4, 10)
    assert names == [] and new.shape == (N, 0)


def test_a_pure_cross_is_found_and_rests_on_its_parents():
    r, X, cat = _levels(2)
    y = r.normal(size=625)[(X[:, 1] * 25 + X[:, 2]).astype(int)] + 0.3 * r.normal(size=N)
    _, _, names = lab.ordered_statistics(X, y, cat, NTR, "regression", 1, 0, 4, 10)
    assert (1, 2) in names


def test_many_levels_help_the_trees(dll):
    r, X, cat = _levels(3)
    y = 1.5 * r.normal(size=600)[X[:, 0].astype(int)] + np.sin(2 * X[:, 3]) + 0.5 * r.normal(size=N)
    kw = {**BASE, "rounds": 300, "patience": 50, "cat_many": 1}
    plain, with_ts = (lab.fit(dll, X, y, cat, NTR, NVA, "regression", **kw, ts=t)["valid"] for t in (0, 1))
    assert with_ts < 0.9 * plain


def test_noise_levels_do_not_hurt_the_trees(dll):
    r, X, cat = _levels(4)
    y = (np.sin(2 * X[:, 3]) + r.normal(size=N) > 0).astype(float)
    kw = {**BASE, "rounds": 300, "patience": 50, "cat_many": 1}
    plain, with_ts = (lab.fit(dll, X, y, cat, NTR, NVA, "binary", **kw, ts=t)["valid"] for t in (0, 2))
    assert with_ts < 1.01 * plain


def test_each_tree_uses_one_permutation(dll):
    r, X, cat = _levels(5)
    y = 1.5 * r.normal(size=600)[X[:, 0].astype(int)] + 0.5 * r.normal(size=N)
    kw = dict(symmetric=1, max_depth=3, min_data=1, rounds=1, patience=9)
    r1 = lab.fit(dll, X, y, cat, NTR, NVA, "regression", ts=1, ts_perms=4, **kw)
    used = np.flatnonzero(r1["importance"][4:] > 0)
    assert len(used) == 1  # column 0 has one statistic; the other three permutations wait for their trees


def test_a_ridge_in_rows_changes_nothing_for_squared_loss_and_frees_pure_leaves(dll):
    r = np.random.default_rng(6)
    X = r.integers(0, 4, (N, 4)).astype(float)
    cat = np.ones(4, np.uint8)
    y = ((X[:, 0] + X[:, 1]) % 4 < 2).astype(float)
    kw = {**BASE, "rounds": 400, "patience": 400}
    a, b = (lab.fit(dll, X, X[:, 0] + r.normal(size=N) * 0, cat, NTR, NVA, "regression", **{**kw, "rounds": 20}, l2_rows=q)["raw"] for q in (0, 1))
    assert np.array_equal(a, b)
    old, new = (lab.fit(dll, X, y, cat, NTR, NVA, "binary", **kw, l2_rows=q)["valid"] for q in (0, 1))
    assert new < 0.5 * old


def test_the_strongest_columns_and_crosses_survive_the_limit(monkeypatch):
    r = np.random.default_rng(8)
    X = np.column_stack([r.integers(0, 30, N) for _ in range(6)]).astype(float)
    weak = sum(0.4 * r.normal(size=30)[X[:, j].astype(int)] for j in range(4))
    y = weak + 2 * r.normal(size=30)[X[:, 5].astype(int)] + 1.5 * r.normal(size=900)[(X[:, 0] * 30 + X[:, 1]).astype(int)] + 0.3 * r.normal(size=N)
    monkeypatch.setattr(lab, "TS_COLUMNS", 4)
    _, kind, names = lab.ordered_statistics(X, y, np.ones(6, np.uint8), NTR, "regression", 1, 0, 2, 10)
    assert len(names) == 4 and len(kind) == 8
    assert (5,) in names and (0, 1) in names


def test_two_level_columns_stay_candidates_for_crosses(dll):
    r = np.random.default_rng(9)
    X = np.column_stack([r.integers(0, 2, N), r.integers(0, 2, N), r.normal(size=N)]).astype(float)
    y = 2.0 * (X[:, 0] != X[:, 1]) + 0.2 * r.normal(size=N)
    kw = dict(symmetric=1, max_depth=1, min_data=1, rounds=40, patience=99, lr=0.3, ts=2, cat_two=1)
    m = lab.fit(dll, X, y, np.array([1, 1, 0], np.uint8), NTR, NVA, "regression", **kw)
    assert m["valid"] < 0.4 * y.std()


@pytest.mark.parametrize("mode", [1, 2])
def test_a_lone_wrong_row_does_not_throw_a_sure_model(dll, mode):
    """Rows with a wrong label in a table that is otherwise solved: the smaller ridge must not chase them, given a cap on the leaves."""
    r = np.random.default_rng(10)
    X = r.normal(size=(N, 3))
    y = (X[:, 0] > 0).astype(float)
    wrong = r.random(N) < 0.02
    y[wrong] = 1 - y[wrong]
    kw = {**BASE, "rounds": 300, "patience": 300}
    old = lab.fit(dll, X, y, np.zeros(3, np.uint8), NTR, NVA, "binary", **kw)["valid"]
    new = lab.fit(dll, X, y, np.zeros(3, np.uint8), NTR, NVA, "binary", **kw, l2_rows=mode, leaf_clip=4.0)["valid"]
    assert new < 1.05 * old


def test_the_ridge_worth_four_rows_does_not_depend_on_the_share_of_a_class(dll):
    """With 1 row in 200 positive a ridge of 1 weighs like 200 rows at the start; mode 2 removes that."""
    r = np.random.default_rng(11)
    X = r.normal(size=(N, 2))
    y = (X[:, 0] > 2.5).astype(float)
    kw = dict(symmetric=1, max_depth=2, min_data=1, rounds=30, patience=99, lr=0.1)
    old, new = (lab.fit(dll, X, y, np.zeros(2, np.uint8), NTR, NVA, "binary", **kw, l2_rows=q, leaf_clip=4.0)["valid"] for q in (1, 2))
    assert new < 0.9 * old


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_arms_of_y1_run(dll, monkeypatch, task):
    import arms_y1
    import bench

    r, X, cat = _levels(7, 300)
    X = X[:900]
    s = r.normal(size=300)[X[:, 0].astype(int)] + X[:, 3]
    y = {"regression": s, "binary": (s > 0) * 1.0, "multiclass": np.digitize(s, [-0.5, 0.5]) * 1.0}[task]
    monkeypatch.setattr(bench, "_DLL", dll)
    monkeypatch.setattr(bench, "load", lambda name: (X, y, cat.astype(bool)))
    monkeypatch.setattr(bench, "ROUNDS", 20)
    arms = [(a, b, {**p, **({"rounds": 20} if b == "lab" else {})}) for a, b, p in arms_y1.ARMS]
    rows = bench.cell(("toy", task, 18, arms))
    assert [q["arm"] for q in rows] == [a for a, _, _ in arms]
    assert not [q["error"] for q in rows if q.get("error")]
    assert all(np.isfinite(q["test"]) for q in rows)
    by = {q["arm"]: q["test"] for q in rows}
    assert by["Y_ts1"] != by["Y_base"] and by["Y_many"] != by["Y_base"]
    assert (by["Y_l2"] == by["Y_base"]) == (task == "regression")
