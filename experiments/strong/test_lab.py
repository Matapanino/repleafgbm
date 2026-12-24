"""Sanity tests of the research trainer on tiny synthetic data (not a benchmark)."""
from arms_k1 import BASE as RECIPE
import lab
import numpy as np
import pytest
import toys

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


MIX = dict(leaf=2, ob_num=10, ob_ops=1, ob_keep=0.7, subsample=0.8)
SYM = dict(symmetric=1, max_depth=4, colsample_node=0.8)
PATH = dict(leaf=2, lin_scale=1, lin_select=1, l2_lin=0.1)
ARMS = {
    "base": {}, "path": dict(leaf=2), "full": dict(leaf=1), "gcv": dict(leaf=1, lin_scale=1, lin_select=1, l2_lin=0.1),
    "oblique": dict(ob_num=-2), "oblique_ls": dict(ob_num=8, ob_weights=2, ob_imp=1), "sym": dict(symmetric=1, max_depth=4),
    "sample": dict(subsample=0.7, colsample_tree=0.8, colsample_node=0.7), "boot": dict(bag_temp=1.0),
    "noise": dict(random_strength=1.0, rs_decay=1), "smooth": dict(path_smooth=5), "loo": dict(loo=1.0),
    "loo_lin": dict(loo=1.0, leaf=2), "gain": dict(gain_linear=1, leaf=2), "trend": dict(trend=1.0, leaf=1), "extra": dict(extra_trees=1),
    "ops_mix": dict(ob_num=10, ob_ops=1), "ops_dp": dict(ob_num=10, ob_ops=2, leaf=2), "ops_pr": dict(ob_num=10, ob_ops=3),
    "group": dict(ob_num=10, ob_ops=1, ob_group=0.5, leaf=2),
    "mix1": dict(MIX, mix=1), "mix2": dict(MIX, mix=2), "mix3": dict(MIX, mix=3),
    "sym_cat": dict(SYM, sym_cat=1, cat_min_group=5), "sym_own": dict(SYM, sym_cat=1, cat_min_group=5, dev_price=1.0),
    "sym_all": dict(MIX, **SYM, sym_cat=1, dev_price=1.0, leaf_oob=1.0), "oob_const": dict(subsample=0.7, leaf_oob=1.0),
    "oob_path": dict(PATH, subsample=0.7, leaf_oob=2.0),
    "exact_mid": dict(thr_place=1, thr_exact=1), "gap_rand": dict(thr_place=2), "exact_pairs": dict(MIX, thr_place=2, thr_exact=1),
    "exact_sym": dict(SYM, thr_place=1, thr_exact=1, sym_cat=1, cat_min_group=5, dev_price=1.0),
    "charge": dict(MIX, gain_charge=1.0, num_leaves=64, min_data=3), "evidence": dict(PATH, min_evidence=0.5, num_leaves=64, min_data=3), "charge_sym": dict(SYM, gain_charge=1.0, sym_cat=1, cat_min_group=1),
    "back": dict(warm_linear=1, lin_binned=1, lin_step=1, subsample=0.8), "lin_mix": dict(lin_every=5, lin_binned=1, lin_step=1, subsample=0.8),
    "honest": dict(honest=1, subsample=0.7, num_leaves=32, min_data=3), "honest_k": dict(MIX, honest=0.3, honest_topk=3), "prune": dict(MIX, honest=0.3, honest_prune=1), "prune_sym": dict(SYM, honest=0.3, honest_prune=1, subsample=0.7, dev_price=0.0), "honest_sym": dict(SYM, honest=1, subsample=0.7, dev_price=0.0),
    "clip": dict(clip=3), "snr": dict(leaf_snr=1.0, min_data=3), "norm": dict(SYM, sym_norm=1, sym_cat=1, cat_min_group=5), "mom": dict(momentum=0.7, lr=0.03),
    "decay": dict(decay=0.05), "avg": dict(avg=8), "anneal": dict(anneal=0.3, subsample=0.8), "recycle": dict(recycle=2, recycle_lag=5, subsample=0.8),
    "optim": dict(MIX, clip=3, avg=8, recycle=1, recycle_lag=5),
    "line": dict(SYM, glm=5, glm_rank=1, glm_pure=0.85, subsample=0.8), "line_pairs": dict(MIX, glm=5, glm_pairs=1, subsample=0.8),
    "slope": dict(SYM, node_line=1, slope_split=1), "joint": dict(SYM, glm_joint=2, glm_rate=0.1, glm_rank=1, subsample=0.8), "step": dict(SYM, node_line=8, line_step=1.0, line_rank=1, line_veto=1),
    "full_node": dict(SYM, glm=5, glm_full=1, glm_pure=0.85, node_line=1, subsample=0.8), "node_leaf": dict(leaf=2, node_line=2),
    "gen": dict(SYM, gen_start=1, gen_share=0.5, gen_disc=0.5, gen_fade=0.01), "gen_col": dict(gen_col=2, gen_weights=0),
    "soft": dict(soft=0.03), "bend": dict(SYM, soft=0.08, soft_tune=4), "bend_auto": dict(MIX, leaf=0, soft=0.08, soft_tune=4, soft_auto=1),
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


def test_mix_draws_every_shape_and_keeps_the_floor(dll):
    for mode in (1, 2, 3):
        shares = run(dll, **dict(MIX, mix=mode, rounds=200, patience=300))["shapes"]
        assert sum(shares) == pytest.approx(1) and min(shares) > 0.08
    assert run(dll, **MIX)["shapes"] == [0, 0, 0]


def test_mix_off_is_the_plain_arm(dll):
    a = run(dll, **MIX)["raw"]
    assert np.array_equal(a, run(dll, **dict(MIX, mix_floor=0.3, mix_halflife=5))["raw"])


def test_symmetric_category_split_isolates_scattered_codes(dll):
    y = np.isin(X[:, 4], [1, 4]).astype(float)  # not reachable with one threshold on the codes
    kw = dict(rounds=1, patience=9, lr=1.0, l2=0.0, symmetric=1, max_depth=1, cat_min_group=5)
    ordered = lab.fit(dll, X, y, CAT, NTR, NVA, "regression", **kw)["valid"]
    subset = lab.fit(dll, X, y, CAT, NTR, NVA, "regression", sym_cat=1, **kw)["valid"]
    assert ordered > 0.3 and subset < 1e-6


def test_leaf_values_from_all_training_rows(dll):
    """Predict copies of the training rows: every leaf value must be the mean over all its rows."""
    Xt, yt = X[:NTR], Y["regression"][:NTR]
    X2, y2 = np.vstack([Xt, Xt, Xt]), np.tile(yt, 3)
    kw = dict(rounds=1, patience=9, lr=1.0, l2=0.0, num_leaves=5, min_data=10, subsample=0.5)

    def gap(w):
        p = lab.fit(dll, X2, y2, CAT, NTR, NTR, "regression", leaf_oob=w, **kw)["raw"][:NTR, 0]
        values = np.unique(p.round(9))
        assert len(values) == 5
        return max(abs(yt[np.isclose(p, v, atol=1e-8)].mean() - v) for v in values)

    assert gap(1.0) < 1e-6 < 1e-3 < gap(0.0)


def test_linear_leaf_uses_left_out_rows_with_their_weight(dll):
    kw = dict(rounds=1, patience=9, lr=1.0, num_leaves=1, **{**PATH, "leaf": 1})
    full = run(dll, subsample=1.0, **kw)["raw"]
    assert np.allclose(run(dll, subsample=0.5, leaf_oob=1.0, **kw)["raw"], full, atol=1e-8)
    assert not np.allclose(run(dll, subsample=0.5, **kw)["raw"], full, atol=1e-3)


def test_own_splits_follow_the_price(dll):
    r = np.random.default_rng(4)
    A, cat = r.normal(size=(N, 8)), np.zeros(8, np.uint8)
    y = 3 * (A[:, 0] > 0) + np.where(A[:, 0] > 0, np.sign(A[:, 1]), np.sign(A[:, 2]))
    kw = dict(rounds=1, patience=9, lr=1.0, symmetric=1, max_depth=2, l2=0.01)
    fit = lambda t, **q: lab.fit(dll, A, t, cat, NTR, NVA, "regression", **{**kw, **q})  # noqa: E731
    shared, own = fit(y), fit(y, dev_price=2.0)
    assert shared["own_share"] == 0 and own["own_share"] > 0
    assert own["valid"] < 0.35 < 0.5 < shared["valid"]
    assert np.array_equal(shared["raw"], fit(y, dev_price=1e9)["raw"])
    noise = r.normal(size=N)
    free, priced = (fit(noise, dev_price=p, rounds=50, max_depth=5, lr=0.05, patience=99)["own_share"] for p in (0.0, 2.0))
    assert free > 0.6 and priced < 0.1, (free, priced)


def test_mix_credit_refuses_leaf_values_that_saw_the_rows(dll):
    with pytest.raises(ValueError, match="credit"):
        run(dll, **dict(MIX, mix=2, leaf_oob=1.0))


@pytest.mark.parametrize("shape", [{}, dict(SYM, colsample_node=1.0), dict(ob_num=6, ob_ops=1)], ids=["leafwise", "symmetric", "pairs"])
def test_gap_placement_keeps_the_training_partition(dll, shape):
    """Moving a cut inside its empty gap may only change rows the tree never saw."""
    Xt, yt = X[:NTR], Y["regression"][:NTR]
    X2, y2 = np.vstack([Xt, Xt, X[NTR:]]), np.concatenate([yt, yt, Y["regression"][NTR:]])
    fit = lambda **q: lab.fit(dll, X2, y2, CAT, NTR, NTR, "regression", rounds=15, patience=99, min_data=10, num_leaves=8, **shape, **q)["raw"]  # noqa: E731
    off = fit()
    for place in (1, 3):
        moved = fit(thr_place=place)
        assert np.allclose(moved[:NTR], off[:NTR], atol=1e-9)
        assert not np.allclose(moved[NTR:], off[NTR:], atol=1e-6)


def test_middle_of_the_gap_generalises_on_a_staircase(dll):
    r = np.random.default_rng(6)
    x = np.floor(r.uniform(0, 12, N)) + 0.3 + 0.4 * r.random(N)  # 12 tracks with empty space between them
    x[NTR:] += r.uniform(-0.25, 0.25, N - NTR)
    A, cat = np.column_stack([x, r.normal(size=N)]), np.zeros(2, np.uint8)
    y = r.permutation(12)[np.floor(x).astype(int)].astype(float)
    kw = dict(rounds=300, patience=300, lr=0.1, min_data=3, num_leaves=16, thr_exact=1)
    left, mid = (lab.fit(dll, A, y, cat, NTR, NVA, "regression", thr_place=p, **kw)["valid"] for p in (3, 1))
    assert mid < 0.1 * left, (mid, left)


def test_exact_search_leaves_the_bin_grid(dll):
    x = np.linspace(0, 1, N)[np.random.default_rng(7).permutation(N)]
    A, y, cat = x[:, None], (x > 0.62).astype(float), np.zeros(1, np.uint8)
    kw = dict(rounds=1, patience=9, lr=1.0, l2=0.0, max_bins=4, min_data=5)
    for shape in (dict(num_leaves=2), dict(symmetric=1, max_depth=1)):
        grid, exact = (lab.fit(dll, A, y, cat, NTR, NVA, "regression", thr_place=1, thr_exact=e, **shape, **kw)["valid"] for e in (0, 1))
        assert exact < 0.08 < 0.2 < grid


def test_evidence_rule_stops_on_noise_and_keeps_growing_on_signal(dll):
    r = np.random.default_rng(9)
    A, cat = r.normal(size=(N, 10)), np.zeros(10, np.uint8)
    clean, noise = np.sin(3 * A[:, 0]) + np.sin(3 * A[:, 1]), r.normal(size=N)
    kw = dict(rounds=30, patience=99, num_leaves=64, min_data=3)
    leaves = lambda t, c: lab.fit(dll, A, t, cat, NTR, NVA, "regression", min_evidence=c, **kw)["leaves"]  # noqa: E731
    assert leaves(noise, 0.0) > 60 and leaves(noise, 1.0) < 8
    assert leaves(clean, 1.0) > 2 * leaves(noise, 1.0)


def test_charge_gives_a_binary_column_a_fair_chance(dll):
    r = np.random.default_rng(10)
    A, cat = r.normal(size=(N, 12)), np.zeros(12, np.uint8)
    A[:, 0] = A[:, 0] > 0
    y = 0.35 * A[:, 0] + r.normal(size=N)
    kw = dict(rounds=40, patience=99, num_leaves=8, subsample=0.6)
    share = [(lambda v: v[0] / v.sum())(lab.fit(dll, A, y, cat, NTR, NVA, "regression", gain_charge=c, **kw)["importance"]) for c in (0.0, 1.0)]
    assert share[1] > 1.3 * share[0], share


def test_bounded_linear_round_solves_a_linear_target(dll):
    w = np.array([1.0, -2.0, 0.5, 1.5, 0.0])
    y = X @ w
    kw = dict(rounds=30, patience=30, lr=0.05, num_leaves=8, min_data=10, subsample=0.8)
    plain = lab.fit(dll, X, y, CAT, NTR, NVA, "regression", **kw)
    back = lab.fit(dll, X, y, CAT, NTR, NVA, "regression", warm_linear=1, lin_binned=1, lin_step=1, **kw)
    assert back["linear_rounds"] == 1 and back["valid"] < 0.4 * plain["valid"]


def test_linear_round_is_refused_when_unseen_rows_get_worse(dll):
    r = np.random.default_rng(5)
    Xn = r.normal(size=(300, 40))
    y = r.normal(size=300)
    kw = dict(rounds=1, patience=5, warm_linear=1, lin_binned=1, l2_lin=1e-6, subsample=0.5)
    fits = [lab.fit(dll, Xn, y, np.zeros(40, np.uint8), 100, 100, "regression", seed=s, lin_step=k, **kw) for s in range(6) for k in (0, 1)]
    free, checked = np.mean([f["valid"] for f in fits[::2]]), np.mean([f["valid"] for f in fits[1::2]])
    assert checked <= free and sum(f["linear_rounds"] for f in fits[1::2]) < 6


def test_linear_round_ignores_outliers(dll):
    Xo = X.copy()
    Xo[NTR + NVA:, 0] = 1e9
    f = lab.fit(dll, Xo, X[:, 0], CAT, NTR, NVA, "regression", rounds=1, warm_linear=1, lin_binned=1)
    assert np.abs(f["raw"][NVA:]).max() < 10


def test_honest_rule_stops_on_noise_and_grows_on_signal(dll):
    r = np.random.default_rng(3)
    noise = r.normal(size=N)
    kw = dict(rounds=40, patience=40, lr=0.05, num_leaves=32, min_data=3, subsample=0.7)
    fit = lambda y, **k: lab.fit(dll, X, y, CAT, NTR, NVA, "regression", **kw, **k)
    assert fit(noise)["leaves"] > 25 and fit(noise, honest=1)["leaves"] < 8
    # Judging node by node loses good splits below a refused one; judging whole branches must not.
    signal, free = fit(Y["regression"], honest=0.3, honest_prune=1), fit(Y["regression"])
    assert signal["leaves"] > 6 and signal["valid"] < 1.05 * free["valid"] and 0 < signal["refused"] < 1
    assert fit(noise, honest=0.3, honest_prune=1)["leaves"] < fit(noise)["leaves"] / 2


def test_honest_and_step_need_rows_outside_the_sample(dll):
    for k in ("honest", "lin_step"):
        with pytest.raises(ValueError, match="outside the sample"):
            run(dll, **{k: 1})


def test_pairs_can_carry_a_missing_bin(dll):
    Xm = X.copy()
    Xm[::3, 0] = np.nan
    kw = dict(ob_num=8, ob_ops=1, subsample=0.8)
    a, b = (run(dll, X=Xm, ob_nan=v, **kw) for v in (0, 1))
    assert not np.array_equal(a["raw"], b["raw"]) and b["valid"] < 1.15 * a["valid"]


def test_average_of_one_iterate_is_that_iterate(dll):
    a, b = run(dll, rounds=1), run(dll, rounds=1, avg=8)
    np.testing.assert_allclose(a["raw"], b["raw"], rtol=1e-12)


def test_averaging_overfits_less(dll):
    y = X[:, 0] + 3 * np.random.default_rng(4).normal(size=N)
    kw = dict(rounds=300, patience=300, lr=0.1, num_leaves=16, min_data=5, subsample=0.8)
    a, b = (lab.fit(dll, X, y, CAT, NTR, NVA, "regression", avg=v, **kw) for v in (0, 8))
    assert b["curve"][-1] < a["curve"][-1]


def test_full_decay_returns_to_the_start(dll):
    f = run(dll, rounds=5, decay=10.0)  # lr * decay = 1
    np.testing.assert_allclose(f["raw"], Y["regression"][:NTR].mean(), rtol=1e-9)


def test_anneal_continues_from_the_best_round(dll):
    kw = dict(rounds=2000, patience=15, subsample=0.8, lr=0.3)
    plain, low = run(dll, **kw), run(dll, anneal=0.3, **kw)
    assert plain["stalls"] == 0 and low["stalls"] == 2
    assert low["valid"] <= plain["valid"] and low["rounds"] > plain["rounds"]


def test_momentum_reaches_the_effective_rate(dll):
    kw = dict(rounds=60, patience=60)
    slow, fast, heavy = run(dll, lr=0.02, **kw), run(dll, lr=0.1, **kw), run(dll, lr=0.02, momentum=0.8, **kw)
    assert heavy["valid"] < 0.8 * slow["valid"] and heavy["valid"] < 1.15 * fast["valid"]


def test_clipping_keeps_the_structure_and_the_mean(dll):
    r = np.random.default_rng(6)
    clean = 1.0 * (X[:, 0] > 0)
    y = clean + 60 * (r.random(N) < 0.02) * r.choice([-1, 1], N)
    err = lambda **k: np.mean([np.mean((lab.fit(dll, X, y, CAT, NTR, NVA, "regression", rounds=30, patience=30, num_leaves=4, min_data=30, seed=s, subsample=0.8, **k)["raw"][NVA:, 0] - clean[NTR + NVA:]) ** 2) for s in range(5)])
    assert err(clip=3) < err()


def test_leaf_noise_shrinks_noise_more_than_signal(dll):
    noise = np.random.default_rng(8).normal(size=N)
    size = lambda y, **k: lab.fit(dll, X, y, CAT, NTR, NVA, "regression", rounds=1, lr=1.0, num_leaves=8, min_data=20, **k)["raw"].std()
    assert size(noise, leaf_snr=1.0) / size(noise) < size(5 * X[:, 0], leaf_snr=1.0) / size(5 * X[:, 0]) - 0.05


def test_old_trees_add_progress_without_new_structure(dll):
    kw = dict(rounds=80, patience=80, lr=0.03, subsample=0.8)
    assert run(dll, recycle=3, recycle_lag=5, **kw)["valid"] < run(dll, **kw)["valid"]


def test_optimiser_levers_refuse_unclear_combinations(dll):
    for bad in (dict(leaf_snr=1, leaf=2), dict(leaf_snr=1, leaf_oob=1, subsample=0.8), dict(avg=8, momentum=0.5), dict(avg=8, anneal=0.3)):
        with pytest.raises(ValueError):
            run(dll, **bad)


NOCAT = np.zeros(5, np.uint8)


def test_one_split_bends_into_a_ramp(dll):
    y = np.tanh(X[:, 0])
    one = lambda **k: lab.fit(dll, X, y, NOCAT, NTR, NVA, "regression", rounds=1, lr=1.0, symmetric=1, max_depth=1, min_data=1, **k)["valid"]
    errors = [one(soft=0.03, soft_tune=k) for k in (0, 4, 16)]
    assert errors[2] < errors[1] < errors[0] < one() and errors[2] < 0.4 * errors[0]


def test_one_split_sharpens_on_a_step(dll):
    y = 1.0 * (X[:, 0] > 0.2)
    one = lambda k: lab.fit(dll, X, y, NOCAT, NTR, NVA, "regression", rounds=1, lr=1.0, symmetric=1, max_depth=1, min_data=1, soft=0.03, soft_tune=k)["valid"]
    assert one(16) < 0.6 * one(0)


def test_bent_trees_fit_a_smooth_target_better(dll):
    y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.1 * np.random.default_rng(2).normal(size=N)
    fit = lambda **k: np.mean([lab.fit(dll, X, y, NOCAT, NTR, NVA, "regression", rounds=300, patience=40, symmetric=1, max_depth=4, min_data=1, subsample=0.8, seed=s, **k)["valid"] for s in range(2)])
    hard, bent, auto = fit(), fit(soft=0.08, soft_tune=4), fit(soft=0.08, soft_tune=4, soft_auto=1)
    assert bent < 0.95 * hard and auto < 0.95 * hard


def test_unseen_rows_can_prefer_the_hard_tree(dll):
    y = 2.0 * (X[:, 0] > 0.3) * (X[:, 1] > 0) + (X[:, 2] > 1)
    f = lab.fit(dll, X, y, NOCAT, NTR, NVA, "regression", rounds=60, patience=60, symmetric=1, max_depth=3, min_data=1, subsample=0.8, soft=0.2, soft_auto=1)
    assert f["bent"] < 0.5


def test_soft_splits_refuse_undefined_combinations(dll):
    for bad in (dict(leaf=2), dict(thr_place=1), dict(recycle=1), dict(soft_auto=1)):
        with pytest.raises(ValueError):
            run(dll, soft=0.03, **bad)


def test_lines_are_learned_as_lines_and_steps_are_left_to_trees(dll):
    r = np.random.default_rng(3)
    line, step = X[:, 0] - X[:, 1], 2.0 * (X[:, 0] > 0.2)
    opts = dict(rounds=300, patience=40, symmetric=1, max_depth=4, min_data=1, subsample=0.8, seed=1)
    use = dict(glm=10, glm_rank=1, glm_pure=0.85)
    fit = lambda y, **k: lab.fit(dll, X, y, NOCAT, NTR, NVA, "regression", **{**opts, **k})
    noisy = line + 0.5 * r.normal(size=N)
    assert fit(noisy, **use)["valid"] < 0.95 * fit(noisy)["valid"]
    first = dict(rounds=1, lr=0.0, glm=1, glm_rate=1.0)  # one line and no tree
    assert fit(step, **first)["valid"] < 0.8 * step.std() and fit(step, **first, glm_pure=0.85)["glm_kept"] == 0


def test_generative_scores_do_not_know_the_label_of_their_row(dll):
    y = (np.random.default_rng(4).random(N) < 0.5).astype(float)  # nothing to learn, so any agreement is a leak
    for depth in (0, 3):
        s, *_ = lab.generate(dll, X, y, NOCAT, NTR, "binary", 2, 0, depth, 4, 1.0, 10.0, 0.5, 1)
        assert s.shape == (1, NTR + lab.GEN_FOLDS * (N - NTR)) and np.corrcoef(s[0, :NTR], y[:NTR])[0, 1] < 0.1


def test_generative_start_learns_and_keeps_the_row_order(dll):
    r = np.random.default_rng(5)
    for task, y in (("binary", (r.random(N) < 1 / (1 + np.exp(-2 * X[:, 0]))).astype(float)), ("regression", X[:, 0] + 0.3 * r.normal(size=N))):
        f = lab.fit(dll, X, y, NOCAT, NTR, NVA, task, rounds=1, lr=0.0, gen_start=1)
        assert f["raw"].shape == (N - NTR, 1) and np.corrcoef(f["raw"][:, 0], X[NTR:, 0])[0, 1] > 0.8


def test_new_helpers_refuse_undefined_combinations(dll):
    for bad in (dict(gen_start=1, decay=0.1), dict(glm=5)):
        with pytest.raises(ValueError):
            run(dll, **bad)


def test_a_node_finds_the_line_of_its_own_region(dll):
    r = np.random.default_rng(6)
    y = np.where(X[:, 2] > 0, 2 + 2 * X[:, 0], -2 * X[:, 0]) + 0.3 * r.normal(size=N)
    for shape in (dict(symmetric=1, max_depth=3), dict(num_leaves=6)):
        fit = lambda **k: lab.fit(dll, X, y, NOCAT, NTR, NVA, "regression", rounds=200, patience=40, min_data=5, seed=1, **shape, **k)
        plain, lines = fit(), fit(node_line=1)
        assert lines["node_lines"] > 0.1 and lines["valid"] < 0.97 * plain["valid"]


def test_no_line_is_taken_from_noise(dll):
    y = np.random.default_rng(7).normal(size=N)
    f = lab.fit(dll, X, y, NOCAT, NTR, NVA, "regression", rounds=40, patience=40, symmetric=1, max_depth=3, min_data=5, node_line=1)
    assert f["node_lines"] < 0.5
    with pytest.raises(ValueError):
        run(dll, node_line=1, clip=2.0)


def _worlds(kind, seed, n=N):
    r = np.random.default_rng(seed)
    Z = r.normal(size=(n, 8))
    if kind == "slope":  # the slope of column 0 depends on the side of column 5, the mean does not
        return Z, Z[:, 0] * np.where(Z[:, 5] > 0, 1.0, -1.0) + 0.5 * r.normal(size=n)
    if kind == "copies":  # the signal is the difference of two noisy copies
        Z[:, 1] = Z[:, 0] + 0.2 * Z[:, 1]
        return Z, 8 * (Z[:, 0] - Z[:, 1]) + 0.5 * r.normal(size=n)
    return np.exp(1.5 * Z), 1.5 * Z[:, 0] - Z[:, 1] + 0.5 * r.normal(size=n)  # straight in the log


def _loss(dll, X, y, **k):
    return lab.fit(dll, X, y, np.zeros(X.shape[1], np.uint8), NTR, NVA, "regression", **{**dict(symmetric=1, max_depth=3, min_data=1, subsample=0.8, rounds=200, patience=30, seed=1), **k})


def test_a_cut_is_found_where_only_the_slope_changes(dll):
    better = []
    for seed in range(3):
        X_, y = _worlds("slope", seed)
        node, slope = _loss(dll, X_, y, node_line=1), _loss(dll, X_, y, node_line=1, slope_split=1)
        assert slope["slope_splits"] > 0 and node["slope_splits"] == 0
        better.append(slope["valid"] / node["valid"])
    assert np.mean(better) < 0.97, better


def test_columns_that_only_matter_together_need_the_joint_line(dll):
    one, all_ = [], []
    for seed in range(3):
        X_, y = _worlds("copies", seed)
        one.append(_loss(dll, X_, y, glm=20, glm_rate=0.1, glm_rank=1, glm_pure=0.85, glm_full=1)["valid"])
        all_.append(_loss(dll, X_, y, glm_joint=2, glm_rate=0.1, glm_rank=1)["valid"])
    assert np.mean(all_) < 0.9 * np.mean(one), (one, all_)


def test_a_line_with_its_own_step_needs_the_rank_score_on_skewed_columns(dll):
    z, rank = [], []
    for seed in range(3):
        X_, y = _worlds("log", seed)
        T = dict(node_line=8, line_step=1.0, line_veto=1)
        z.append(_loss(dll, X_, y, **T)["valid"]); rank.append(_loss(dll, X_, y, line_rank=1, **T)["valid"])
    assert np.mean(rank) < 0.95 * np.mean(z), (z, rank)


def test_the_joint_line_does_no_harm_with_more_columns_than_it_keeps(dll):
    r = np.random.default_rng(3)
    X_ = r.normal(size=(N, 90)); y = X_[:, 70] - X_[:, 3] + 0.5 * r.normal(size=N)
    f = _loss(dll, X_, y, glm_joint=2, glm_rate=0.1, glm_rank=1)
    # two useful columns of 90: a ridge shrinks all alike, so no gain is expected
    assert np.isfinite(f["raw"]).all() and f["valid"] < 1.02 * _loss(dll, X_, y)["valid"]


# ---- lane smooth: a cross-fitted smooth model as the start of boosting, or as the rival of every tree ----
def _relabel(y, i, task):
    y = y.copy()
    y[i] = y[i] + 3.0 if task == "regression" else (y[i] + 1) % (2 if task == "binary" else 3)
    return y


@pytest.mark.parametrize("task", list(Y))
def test_smooth_score_of_a_training_row_never_saw_its_label(task):
    i = 7
    g0, fold = lab.smooth_scores(X, Y[task], CAT, NTR, task, 3, 0, 5, metric=3)
    g1, _ = lab.smooth_scores(X, _relabel(Y[task], i, task), CAT, NTR, task, 3, 0, 5, metric=3)
    same = np.r_[fold == fold[i], np.zeros(N - NTR, bool)]
    assert np.array_equal(g0[:, same], g1[:, same])  # bit for bit: no choice inside the fit saw the row either
    assert not np.array_equal(g0[:, :NTR][:, ~same[:NTR]], g1[:, :NTR][:, ~same[:NTR]]) and not np.array_equal(g0[:, NTR:], g1[:, NTR:])
    a, b = (lab.smooth_scores(X, y, CAT, NTR, task, 3, 0, 1)[0] for y in (Y[task], _relabel(Y[task], i, task)))
    assert a[0, i] != b[0, i]  # the in-sample control does see it


def test_smooth_scores_never_read_labels_after_the_training_rows():
    y = Y["regression"].copy()
    g0, _ = lab.smooth_scores(X, y, CAT, NTR, "regression", 1, 0, 5)
    y[NTR:] = 1e6
    lab._SM_MEMO.clear()  # the memo is keyed on the training labels only
    assert np.array_equal(g0, lab.smooth_scores(X, y, CAT, NTR, "regression", 1, 0, 5)[0])


@pytest.mark.parametrize("task", list(Y))
def test_smooth_start_and_race_run_and_off_is_off(dll, task):
    base = run(dll, task, subsample=0.8)
    off = run(dll, task, subsample=0.8, sm_start=0, sm_race=1, sm_metric=3, sm_edge=1.0)  # sm_start 0 switches all of it off
    assert np.array_equal(base["raw"], off["raw"]) and off["sm_rounds"] == 0
    for kw in (dict(sm_start=5), dict(sm_start=5, sm_race=1, sm_metric=3), dict(sm_start=5, sm_race=1, sm_kernel=1)):
        f = run(dll, task, subsample=0.8, **kw)
        assert np.isfinite(f["raw"]).all() and f["raw"].shape == base["raw"].shape and 0 <= f["sm_rounds"] <= 1
    with pytest.raises(ValueError):
        run(dll, task, sm_start=5, sm_race=1)  # the race needs rows outside the sample


def test_smooth_model_with_missing_values_and_without_numeric_columns(dll):
    Xm = np.where(np.random.default_rng(1).random(X.shape) < 0.2, np.nan, X)
    Xm[:, 4] = X[:, 4]
    assert np.isfinite(run(dll, X=Xm, subsample=0.8, sm_start=5, sm_race=1)["raw"]).all()
    kw = dict(rounds=30, subsample=0.8)
    a, b = (lab.fit(dll, X[:, 4:], Y["regression"], CAT[4:], NTR, NVA, "regression", **kw, **extra) for extra in ({}, dict(sm_start=5, sm_race=1)))
    assert np.array_equal(a["raw"], b["raw"])  # nothing numeric: no smooth model, the trainer is untouched


def test_race_takes_the_line_for_a_smooth_surface_and_the_tree_for_jumps(dll):
    r = np.random.default_rng(5)
    Xs, none = r.normal(size=(900, 6)), np.zeros(6, np.uint8)
    smooth = Xs[:, 0] * Xs[:, 1] + np.sin(2 * Xs[:, 2]) + 0.1 * r.normal(size=900)
    jumps = 2.0 * (Xs[:, 0] > 0.2) - 1.5 * (Xs[:, 1] < -0.3) + 0.1 * r.normal(size=900)
    g, _ = lab.smooth_scores(Xs, smooth, none, 500, "regression", 1, 0, 5)
    assert np.mean((g[0, :500] - smooth[:500]) ** 2) < 0.35 * smooth.var() and np.mean((g[0, 500:] - smooth[500:]) ** 2) < 0.35 * smooth.var()
    kw = dict(symmetric=1, max_depth=4, subsample=0.8, rounds=15, patience=15, lr=0.1, sm_start=5, sm_race=1)  # early rounds: later ones fit noise
    a, b = (lab.fit(dll, Xs, y, none, 500, 200, "regression", **kw) for y in (smooth, jumps))
    print("share of rounds won by the line: smooth", a["sm_rounds"], "jumps", b["sm_rounds"])
    assert a["sm_rounds"] > 2 * b["sm_rounds"]


def test_a_pair_that_only_lines_use_stays_in_the_pool(dll):
    """The product of two columns is a straight line in its pair column: the lines take it, no split ever earns it a place."""
    from arms_e1 import ARMS as E1
    base = dict({k: v for k, _, v in E1}["S_full_node"], ob_keep=0.8, rounds=300, patience=40)
    loss = {0.0: [], 0.25: []}
    for seed in range(3):
        r = np.random.default_rng(seed)
        A = r.normal(size=(1400, 12))
        y = A[:, 0] * A[:, 1] - 0.8 * A[:, 2] * A[:, 3] + 0.7 * r.normal(size=1400)
        for q in loss:
            f = lab.fit(dll, A, y, np.zeros(12, np.uint8), 400, 200, "regression", seed=seed, **base, ob_lines=q)
            loss[q].append(np.sqrt(np.mean((f["raw"][200:, 0] - y[600:]) ** 2)))
    assert np.mean(loss[0.25]) < 0.95 * np.mean(loss[0.0])


def test_the_line_places_change_nothing_when_no_pair_is_a_line(dll):
    kw = dict(symmetric=1, max_depth=4, ob_num=10, ob_ops=1, ob_keep=0.8, subsample=0.8, glm=5, glm_rank=1, glm_full=1)
    for task in Y:
        assert np.array_equal(run(dll, task, **kw)["raw"], run(dll, task, **kw, ob_z=3.0)["raw"])


@pytest.mark.parametrize("kind", ["region", "b_clean", "m_mixed"])
def test_a_drawn_column_lets_slope_cuts_see_classes(dll, kind):
    X, y, cat, task = toys.world(kind, 700, np.random.default_rng(3))
    base = {**toys.BASES["S_full_node"], "slope_split": 1, "rounds": 60, "patience": 60}
    fit = lambda **q: lab.fit(dll, X, y, cat, 400, 150, task, 4 if task == "multiclass" else 1, **{**base, **q})
    off, one = fit(), fit(slope_draw=1)
    if task == "regression":  # 1 means classes only
        assert np.array_equal(off["raw"], one["raw"]) and not np.array_equal(off["raw"], fit(slope_draw=2)["raw"])
    else:
        assert one["slope_splits"] > off["slope_splits"]


# ---- lane classes: logistic refit (sm_logit), choice of the metric on rows it did not see (sm_pick), scores as columns (sm_col)
CLS = [dict(pick=1), dict(pick=2), dict(pick=1, logit=4), dict(pick=2, logit=4), dict(metric=1, logit=4), dict(linear=1, logit=4)]


def _cls_scores(y, task, folds=5, **kw):
    lab._SM_MEMO.clear()
    return lab.smooth_scores(X, y, CAT, NTR, task, 3, 0, folds, 120, kw.get("metric", 3), 2, kw.get("linear", 0), kw.get("logit", 0), kw.get("pick", 0))


@pytest.mark.parametrize("task", list(Y))
@pytest.mark.parametrize("kw", CLS)
def test_classes_score_of_a_training_row_never_saw_its_label(task, kw):
    i = 7
    g0, fold = _cls_scores(Y[task], task, **kw)
    g1, _ = _cls_scores(_relabel(Y[task], i, task), task, **kw)
    same = np.r_[fold == fold[i], np.zeros(N - NTR, bool)]
    # bit for bit: neither the fit nor the choice of bandwidth, penalty, metric or stopping point of the logistic path saw the row
    assert np.array_equal(g0[:, same], g1[:, same])
    assert not np.array_equal(g0[:, :NTR][:, ~same[:NTR]], g1[:, :NTR][:, ~same[:NTR]]) and not np.array_equal(g0[:, NTR:], g1[:, NTR:])
    a, b = (_cls_scores(y, task, 1, **kw)[0] for y in (Y[task], _relabel(Y[task], i, task)))
    assert not np.array_equal(a[:, i], b[:, i])  # the in-sample control does see it


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_classes_scores_never_read_labels_after_the_training_rows_and_are_log_odds(task):
    y = Y[task].copy()
    g0, _ = _cls_scores(y, task, pick=1, logit=4)
    y[NTR:] = 0
    assert np.array_equal(g0, _cls_scores(y, task, pick=1, logit=4)[0])
    y, held = Y[task], slice(NTR, N)
    prior = np.log(np.bincount(y[:NTR].astype(int)) / NTR)
    raw = g0[:, held].T if task == "multiclass" else np.column_stack([0 * g0[0, held], g0[0, held]])
    ll = lambda r: np.mean(np.log(np.exp(r - r.max(1, keepdims=True)).sum(1)) + r.max(1) - r[np.arange(len(r)), y[held].astype(int)])
    assert ll(raw) < 0.7 * ll(np.tile(prior, (N - NTR, 1)))  # read as they are, without any rescaling, they beat the prior on unseen rows
    if task == "multiclass":
        assert np.allclose(np.exp(g0).sum(axis=0), 1, atol=1e-6)
    ls = _cls_scores(y, task, pick=1)[0]
    assert not np.array_equal(ls, g0) and np.abs(ls).max() <= np.log(0.98 / 0.02 * 3) + 1e-9  # the least-squares shares stay clipped


def test_classes_logit_changes_nothing_for_regression_and_pick_needs_both_metrics():
    a = _cls_scores(Y["regression"], "regression", pick=1)[0]
    assert np.array_equal(a, _cls_scores(Y["regression"], "regression", pick=1, logit=4)[0])
    for metric in (1, 2):  # with one metric there is nothing to pick
        assert np.array_equal(_cls_scores(Y["binary"], "binary", metric=metric)[0], _cls_scores(Y["binary"], "binary", metric=metric, pick=1)[0])


def test_classes_pick_takes_the_scales_for_an_axis_world_and_the_matrix_for_a_turned_one():
    r = np.random.default_rng(5)
    Z = r.normal(size=(1400, 8))
    worlds = {1: Z[:, 0] * Z[:, 1] + 0.5 * Z[:, 2], 2: np.sin(1.5 * Z[:, :4].sum(axis=1)) + np.cos(Z[:, 4:].sum(axis=1))}
    for want, f in worlds.items():
        T = (f + 0.3 * r.normal(size=1400))[:, None]
        got, got2 = (lab._sm_fit(Z[:400], T[:400], 120, 3, 2, 0, 0, pick=p)(Z[400:]) for p in (1, 2))
        one, two = (lab._sm_fit(Z[:400], T[:400], 120, k, 2, 0, 0)(Z[400:]) for k in (1, 2))
        err = [np.mean((g[:, 0] - f[400:]) ** 2) for g in (one, two)]
        assert int(np.argmin(err)) + 1 == want and np.array_equal(got, (one, two)[want - 1]) and np.array_equal(got2, got)  # the better one on 1000 fresh rows is the one picked


@pytest.mark.parametrize("task", list(Y))
def test_classes_options_run_and_off_is_off(dll, task):
    base = run(dll, task, subsample=0.8)
    off = run(dll, task, subsample=0.8, sm_start=0, sm_race=1, sm_logit=8, sm_pick=1, sm_col=1)  # sm_start 0 switches all of it off
    assert np.array_equal(base["raw"], off["raw"])
    SMK = dict(subsample=0.8, sm_start=5, sm_race=1, sm_metric=3, sm_feats=120)
    old = run(dll, task, **SMK)
    for kw in (dict(sm_pick=1), dict(sm_logit=4), dict(sm_pick=1, sm_logit=4), dict(sm_col=1), dict(sm_col=2), dict(sm_col=1, sm_logit=4, sm_pick=2)):
        f = run(dll, task, **SMK, **kw)
        assert np.isfinite(f["raw"]).all() and f["raw"].shape == base["raw"].shape and 0 <= f["sm_rounds"] <= 1
        if kw.get("sm_col") == 2:
            assert f["sm_rounds"] == 0 and len(f["importance"]) == X.shape[1] + (3 if task == "multiclass" else 1)
        if kw == dict(sm_logit=4) and task == "regression":
            assert np.array_equal(f["raw"], old["raw"])


def test_classes_centred_scores_carry_nothing_of_the_own_folds_labels():
    y = Y["regression"]; y2 = _relabel(y, 7, "regression")
    for center, linear in ((0, 1), (1, 1), (1, 0)):
        lab._SM_MEMO.clear()
        g0, fold = lab.smooth_scores(X, y, CAT, NTR, "regression", 1, 0, 5, 120, 1, 2, linear, 0, 0, center)
        g1, _ = lab.smooth_scores(X, y2, CAT, NTR, "regression", 1, 0, 5, 120, 1, 2, linear, 0, 0, center)
        same = fold == fold[7]
        move = (g1 - y2[:NTR].mean()) - (g0 - y[:NTR].mean())  # how score - prior moved
        if center:  # nothing of the fold's own labels is left in score - prior
            assert np.abs(move[0, :NTR][same]).max() < 1e-12
        else:  # as built by lane smooth: the score itself is untouched, score - prior moves against the label
            assert np.array_equal(g0[0, :NTR][same], g1[0, :NTR][same]) and np.abs(move[0, :NTR][same]).min() > 1e-6
    r = np.random.default_rng(3)
    for task, logit in (("regression", 0), ("binary", 0), ("binary", 4)):  # labels that mean nothing, 20 draws
        c = np.zeros((20, 2))
        for t in range(20):
            yy = r.normal(size=N) if task == "regression" else 1.0 * (r.random(N) < 0.5)
            for center in (0, 1):
                lab._SM_MEMO.clear()
                c[t, center] = np.corrcoef(lab.smooth_scores(X, yy, CAT, NTR, task, 3, t, 5, 120, 1, 2, 1, logit, 0, center)[0][0, :NTR], yy[:NTR])[0, 1]
        m, se = c.mean(axis=0), c.std(axis=0, ddof=1) / 20 ** 0.5
        print(task, "logit", logit, "correlation of a training row's score with its own label: as built %.3f +-%.3f, centred %.3f +-%.3f" % (m[0], se[0], m[1], se[1]))
        assert m[0] < -3 * se[0] and m[1] > m[0] + 0.02  # as built it runs against the label; centring takes most of that away


def _rmse(raw, y, a, b):
    return float(np.sqrt(np.mean((raw[a:b, 0] - y[a:b]) ** 2)))


def test_held_out_rows_refuse_pair_columns_that_only_flatter_the_sample(dll):
    r = np.random.default_rng(3)
    X = r.integers(0, 6, size=(900, 5)).astype(float)
    cut = 2.0 * (X[:, 0] > 2) + 1.0 * (X[:, 1] > 3)
    p = {**RECIPE, "sym_cat": 0, "glm": 0, "node_line": 0, "glm_pairs": 0, "rounds": 150, "patience": 150}
    noisy = cut + 1.0 * r.normal(size=900)
    fits = {m: lab.fit(dll, X, noisy, np.zeros(5, bool), 500, 200, "regression", seed=1, **{**p, "ob_honest": m}) for m in (0, 1, 2)}
    assert fits[0]["refused"] == 0 < min(fits[1]["refused"], fits[2]["refused"])
    assert max(fits[1]["oblique_share"], fits[2]["oblique_share"]) < fits[0]["oblique_share"]
    Z = r.normal(size=(900, 5))
    y = Z[:, 0] * Z[:, 1]  # here the pairs are the signal and must survive
    kept = lab.fit(dll, Z, y, np.zeros(5, bool), 500, 200, "regression", seed=1, **{**p, "ob_honest": 2})
    assert kept["oblique_share"] > 0.3


def test_lines_in_the_leaves_follow_a_slope_per_leaf(dll):
    r = np.random.default_rng(4)
    X = r.uniform(-1, 1, size=(1200, 2))
    y = np.where(X[:, 0] > 0, 3 * X[:, 1] + 4, -3 * X[:, 1] - 4)  # the shift lets the first cut find the two halves
    p = {**RECIPE, "sym_cat": 0, "glm": 0, "glm_pairs": 0, "ob_num": 0, "max_depth": 1, "lr": 0.3, "rounds": 25, "patience": 25, "line_scale": 1}
    e = [lab.fit(dll, X, y, np.zeros(2, bool), 800, 200, "regression", seed=1, **{**p, "leaf_line": v})["raw"] for v in (0, 1)]
    assert _rmse(e[1], y[800:], 200, 400) < 0.5 * _rmse(e[0], y[800:], 200, 400)


def test_a_line_inside_a_node_stays_flat_outside_the_range_of_the_node(dll):
    r = np.random.default_rng(5)
    side = r.random(1200) < 0.5
    a = np.where(side, r.uniform(0, 1, 1200), r.choice([-1, 1], 1200) * r.uniform(10, 11, 1200))  # no line over all rows
    y = np.where(side, 5 * a, -20.0)
    X = np.column_stack([side.astype(float), a])
    far = np.arange(1000, 1200)
    X[far] = [1.0, 10.5]  # never seen together in training
    p = {**RECIPE, "sym_cat": 0, "glm": 0, "glm_pairs": 0, "ob_num": 0, "max_depth": 2, "min_data": 5, "rounds": 60, "patience": 60, "leaf_line": 1, "line_scale": 1}
    top = [np.abs(lab.fit(dll, X, y, np.zeros(2, bool), 800, 200, "regression", seed=1, **{**p, "line_clip": v})["raw"][200:, 0]).max() for v in (0, 1)]
    assert top[1] < 8 and top[0] > 2 * top[1]  # the largest target in that half is 5


def test_a_repeated_number_is_also_a_name(dll):
    r = np.random.default_rng(6)
    level = r.integers(0, 25, 1600)
    y = r.normal(size=25)[level]
    X = np.column_stack([level * 1.5, r.normal(size=1600)])
    p = {**RECIPE, "ob_num": 0, "glm": 0, "glm_pairs": 0, "node_line": 0, "max_depth": 2, "rounds": 30, "patience": 30}
    e = [_rmse(lab.fit(dll, X, y, np.zeros(2, bool), 1000, 300, "regression", seed=1, **{**p, "num_cat": v})["raw"], y[1000:], 300, 600) for v in (0, 1)]
    assert e[1] < 0.7 * e[0]


@pytest.mark.parametrize("bad", [dict(symmetric=0), dict(glm_exact=2), dict(subsample=1.0)])
def test_held_out_comparison_rejects_what_it_is_not_defined_for(dll, bad):
    X = np.random.default_rng(0).normal(size=(100, 3))
    with pytest.raises(ValueError):
        lab.fit(dll, X, X[:, 0], np.zeros(3, bool), 60, 20, "regression", **{**RECIPE, "ob_honest": 1, **bad})
