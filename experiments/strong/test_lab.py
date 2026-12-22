"""Sanity tests of the research trainer on tiny synthetic data (not a benchmark)."""
import lab
import numpy as np
import pytest

rng = np.random.default_rng(0)
N, NTR, NVA = 900, 500, 200
X = rng.normal(size=(N, 5))
CAT = np.array([0, 0, 0, 0, 1], np.uint8)
X[:, 4] = rng.integers(0, 6, N)
SIG = np.sin(2 * X[:, 0]) + (X[:, 1] + X[:, 2] > 0) + 0.5 * X[:, 3] + (X[:, 4] == 2)
Y = {"regression": SIG + 0.1 * rng.normal(size=N), "binary": (SIG > SIG.mean()).astype(float),
     "multiclass": np.digitize(SIG, np.quantile(SIG, [0.33, 0.66])).astype(float)}


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return lab.build(tmp_path_factory.mktemp("lab"))


def run(dll, task="regression", X=X, **kw):
    kw = {"rounds": 120, "patience": 30, "lr": 0.1, "min_data": 10, "num_leaves": 8, **kw}
    return lab.fit(dll, X, Y[task], CAT, NTR, NVA, task, n_classes=3, **kw)


ARMS = {
    "base": {}, "path": dict(leaf=2), "full": dict(leaf=1), "gcv": dict(leaf=1, lin_scale=1, lin_select=1, l2_lin=0.1),
    "oblique": dict(ob_num=-2), "oblique_ls": dict(ob_num=8, ob_weights=2, ob_imp=1), "sym": dict(symmetric=1, max_depth=4),
    "sample": dict(subsample=0.7, colsample_tree=0.8, colsample_node=0.7), "boot": dict(bag_temp=1.0),
    "noise": dict(random_strength=1.0, rs_decay=1), "smooth": dict(path_smooth=5), "loo": dict(loo=1.0),
    "loo_lin": dict(loo=1.0, leaf=2), "gain": dict(gain_linear=1, leaf=2), "trend": dict(trend=1.0, leaf=1), "extra": dict(extra_trees=1),
    "ops_mix": dict(ob_num=10, ob_ops=1), "ops_dp": dict(ob_num=10, ob_ops=2, leaf=2), "ops_pr": dict(ob_num=10, ob_ops=3),
    "group": dict(ob_num=10, ob_ops=1, ob_group=0.5, leaf=2),
    "warm": dict(warm_linear=2), "rank": dict(leaf=2, z_rank=1), "evolve": dict(ob_num=10, ob_ops=1, ob_keep=0.7),
}


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_learns(dll, arm, task):
    r = run(dll, task, **ARMS[arm])
    assert np.isfinite(r["raw"]).all()
    first, best = r["curve"][0], r["valid"]
    assert best < 0.75 * first, (first, best)


def test_deterministic(dll):
    kw = dict(ob_num=8, subsample=0.7, random_strength=1.0)
    assert np.array_equal(run(dll, **kw)["raw"], run(dll, **kw)["raw"])


def test_labels_after_train_do_not_change_the_fit(dll):
    a = lab.fit(dll, X, Y["regression"], CAT, NTR, NVA, "regression", rounds=20, patience=99, leaf=2, ob_num=5)
    y2 = Y["regression"].copy()
    y2[NTR + NVA:] = 1e6  # test labels must never be read
    b = lab.fit(dll, X, y2, CAT, NTR, NVA, "regression", rounds=20, patience=99, leaf=2, ob_num=5)
    assert np.array_equal(a["raw"], b["raw"])


def test_learned_nan_direction_beats_left_only(dll):
    # Missing rows behave like the high side, so "always left" needs extra splits.
    Xn = X.copy()
    y = (Xn[:, 0] > 0.8).astype(float)
    miss = rng.random(N) < 0.3
    y[miss] = 1.0
    Xn[miss, 0] = np.nan
    kw = dict(rounds=1, patience=9, num_leaves=2, lr=1.0, l2=0.0)
    left = lab.fit(dll, Xn, y, CAT, NTR, NVA, "regression", **kw)["valid"]
    learned = lab.fit(dll, Xn, y, CAT, NTR, NVA, "regression", nan_learn=1, **kw)["valid"]
    assert learned < 0.1 * left


def test_random_products_find_a_pure_interaction(dll):
    y = X[:, 0] * X[:, 1]
    kw = dict(rounds=60, patience=99, lr=0.1, num_leaves=6, min_data=10)
    plain = lab.fit(dll, X, y, CAT, NTR, NVA, "regression", **kw)["valid"]
    crossed = lab.fit(dll, X, y, CAT, NTR, NVA, "regression", ob_num=12, ob_ops=2, **kw)
    assert crossed["valid"] < 0.6 * plain
    assert crossed["oblique_share"] > 0.2


def test_evolving_pool_keeps_useful_pairs(dll):
    """With many distractors a surviving pool uses the true product more than fresh draws."""
    r = np.random.default_rng(5)
    A = r.normal(size=(N, 12))
    y = A[:, 0] * A[:, 1]
    cat = np.zeros(12, np.uint8)
    kw = dict(rounds=150, patience=200, lr=0.1, num_leaves=6, min_data=10, ob_num=6, ob_ops=2)
    fresh = lab.fit(dll, A, y, cat, NTR, NVA, "regression", **kw)["valid"]
    kept = lab.fit(dll, A, y, cat, NTR, NVA, "regression", ob_keep=0.5, **kw)["valid"]
    assert kept < 0.8 * fresh


def test_warm_linear_solves_a_linear_target(dll):
    Xc = np.clip(X, -1.5, 5)  # train covers the whole range: leaf inputs are clipped to it
    Xc[:, [0, 3]] = np.minimum(Xc[:, [0, 3]], 1.5)
    y = 2 * Xc[:, 0] - Xc[:, 3]
    kw = dict(rounds=5, patience=99, lr=0.05)
    assert lab.fit(dll, Xc, y, CAT, NTR, NVA, "regression", warm_linear=1, **kw)["valid"] < 0.001 * y.std()


def test_category_pairs_find_a_pure_cross(dll):
    r = np.random.default_rng(3)
    A = np.column_stack([r.integers(0, 6, N), r.integers(0, 6, N), r.normal(size=N)]).astype(float)
    y = r.normal(size=36)[(A[:, 0] * 6 + A[:, 1]).astype(int)]
    cat = np.array([1, 1, 0], np.uint8)
    kw = dict(rounds=40, patience=99, lr=0.2, num_leaves=4, min_data=5, cat_min_group=5, cat_smooth=1)
    plain = lab.fit(dll, A, y, cat, NTR, NVA, "regression", **kw)["valid"]
    crossed = lab.fit(dll, A, y, cat, NTR, NVA, "regression", ob_cats=1, **kw)["valid"]
    assert crossed < 0.7 * plain


def test_importance_finds_the_signal(dll):
    r = lab.fit(dll, X, 3 * X[:, 3], CAT, NTR, NVA, "regression", rounds=10, patience=99)
    assert r["importance"].argmax() == 3


@pytest.mark.parametrize("leaf", [0, 1])
@pytest.mark.parametrize("task", ["regression", "binary"])
def test_matches_library_reference(dll, task, leaf):
    """With identical bins and settings the lab reproduces the shipped library."""
    from repleafgbm import RepLeafClassifier, RepLeafRegressor

    Xn, y = np.round(X[:, :4], 1), Y[task]  # few distinct values: both sides use the same bins
    cls = RepLeafRegressor if task == "regression" else RepLeafClassifier
    # A vanishing ridge: the lab standardises y and also shrinks the leaf mean, the library does neither.
    ref = cls(n_estimators=25, learning_rate=0.1, num_leaves=6, min_samples_leaf=25, l2_leaf=1e-7,
              leaf_model=["constant", "embedded_linear"][leaf])
    ref.fit(Xn[:NTR], y[:NTR])
    ntr_only = lab.fit(dll, Xn, y, CAT[:4], NTR, N - NTR, task, rounds=25, patience=99, lr=0.1, num_leaves=6,
                       min_data=25, l2=1e-7, l2_lin=1e-7, leaf=leaf,
                       min_linear=50)  # the estimator uses 2 * min_samples_leaf
    want = ref.predict(Xn[NTR:]) if task == "regression" else ref.predict_proba(Xn[NTR:])[:, 1]
    got = ntr_only["raw"][:, 0] if task == "regression" else 1 / (1 + np.exp(-ntr_only["raw"][:, 0]))
    if ntr_only["best_round"] < 25:
        pytest.skip("best round differs from the fixed-length reference")
    # float32 representation columns in the lab
    assert np.abs(got - want).max() < (1e-5 if leaf == 0 else 2e-3), np.abs(got - want).max()
