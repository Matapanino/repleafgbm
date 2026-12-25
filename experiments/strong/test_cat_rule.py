import contextlib

import cat_rule
import numpy as np
import pandas as pd
import pytest
from repleafgbm import RepLeafRegressor

lgb = pytest.importorskip("lightgbm")


def table(seed, levels, n=1500):
    r = np.random.default_rng(seed)
    p = 0.6 / levels + 0.4 * r.dirichlet(np.full(levels, 1.5))
    c = np.sort(r.choice(levels, n, p=p))
    while np.unique(c, return_counts=True)[1].min() <= 0.012 * n:  # LightGBM drops the rarest 1% of the rows when it bins; that is not part of the rule
        c = np.sort(r.choice(levels, n, p=p))
    return c, r.normal(size=levels)[c] + 0.3 * r.normal(size=n)


def first_left(c, y, **kw):
    """Categories on the left of the first split, up to swapping the sides."""
    m = RepLeafRegressor(n_estimators=1, num_leaves=2, leaf_model="constant", split_backend="numpy", min_samples_leaf=20, l2_leaf=0.0, **kw).fit(pd.DataFrame({"c": pd.Categorical(c)}), y)
    p = m.predict(pd.DataFrame({"c": pd.Categorical(np.unique(c), categories=np.unique(c))}))
    return frozenset(np.unique(c)[p == p.max()])


@pytest.mark.parametrize("levels", [2, 3, 4, 5, 6, 12, 25])
def test_first_split_is_the_one_lightgbm_makes(levels):
    hits = 0
    for s in range(25):
        c, y = table(s, levels)
        b = lgb.train(dict(objective="regression", num_leaves=2, learning_rate=1.0, min_data_in_leaf=20, min_sum_hessian_in_leaf=0, lambda_l2=0, verbose=-1, num_threads=1, max_bin=255, min_data_in_bin=1),
                      lgb.Dataset(c[:, None].astype(float), y - y.mean(), categorical_feature=[0], params=dict(min_data_in_bin=1, verbose=-1)), 1)
        q = b.predict(np.unique(c)[:, None].astype(float))
        theirs = frozenset(np.unique(c)[q == q.max()])
        with cat_rule.lightgbm_rule():
            ours = first_left(c, y)
        every = frozenset(np.unique(c))
        # LightGBM sends the categories it may not use to the right; ours does too, so only the used side has to agree
        hits += ours == theirs or every - ours == theirs
    assert hits == 25


def test_small_nodes_can_use_a_category_and_the_patch_goes_away():
    c, y = table(1, 6, 240)
    assert len(first_left(c, y)) in (0, len(np.unique(c)))  # the library: fewer than two categories with 100 rows
    with cat_rule.lightgbm_rule():
        assert 0 < len(first_left(c, y)) < len(np.unique(c))
    assert len(first_left(c, y)) in (0, len(np.unique(c)))


def small(kind=None, seed=0, missing=False):
    """A True/False column that is True in 90 of 400 rows and adds 1 to the target."""
    r = np.random.default_rng(seed)
    b = np.arange(400) < 90
    df = pd.DataFrame({"b": pd.Series(np.where(b, "yes", "no")), "x": r.normal(size=400)})
    if missing:
        df.loc[r.random(400) < 0.1, "b"] = None
    y = b + 0.1 * r.normal(size=400)
    with cat_rule.few_levels(kind) if kind else contextlib.nullcontext():
        m = RepLeafRegressor(n_estimators=60, leaf_model="constant", split_backend="numpy").fit(df, y)
    p = m.predict(pd.DataFrame({"b": ["yes", "no"], "x": [0.0, 0.0]}))
    return p[0] - p[1]


@pytest.mark.parametrize("missing", [False, True])
def test_two_levels_need_no_guard_of_their_own(missing):
    assert abs(small(missing=missing)) < 0.2  # the library as it is never uses the column
    for kind in ("column", "node", "missing", "rest"):
        assert small(kind, missing=missing) > 0.9


def fits(levels, kind=None, n=900, seed=1, rare=0):
    r = np.random.default_rng(seed)
    c = np.r_[r.integers(0, levels, n - rare), np.full(rare, levels)]
    y = (c == levels) * 5.0 + (c == 0) * 0.5 + 0.3 * r.normal(size=n)
    df = pd.DataFrame({"c": pd.Categorical(c), "x": r.normal(size=n)})
    with cat_rule.few_levels(kind) if kind else contextlib.nullcontext():
        return RepLeafRegressor(n_estimators=20, leaf_model="constant", split_backend="numpy").fit(df, y).predict(df), y, c


def test_more_than_two_levels_are_left_as_they_are_unless_all_rare_ones_are_split_off():
    """Three levels of 300 rows and one of 30 with a large effect: only ``rest`` can reach it."""
    plain, y, c = fits(3, rare=30)
    assert np.array_equal(fits(3, "column", rare=30)[0], plain)
    out = c == 3
    assert abs(plain[out].mean() - 5) > 1 and abs(fits(3, "rest", rare=30)[0][out].mean() - 5) < 0.6
    # enough rows everywhere: nothing to change
    assert all(np.array_equal(fits(4, k)[0], fits(4)[0]) for k in ("column",))


def test_yes_or_nothing_is_split_only_when_missing_counts():
    r = np.random.default_rng(0)
    b = r.random(600) < 0.5
    df, y = pd.DataFrame({"b": pd.Series(np.where(b, "yes", None)), "x": r.normal(size=600)}), b + 0.1 * r.normal(size=600)
    found = {}
    for kind in (None, "node", "missing"):
        with cat_rule.few_levels(kind) if kind else contextlib.nullcontext():
            m = RepLeafRegressor(n_estimators=60, leaf_model="constant", split_backend="numpy").fit(df, y)
        p = m.predict(pd.DataFrame({"b": pd.Series(["yes", None]), "x": [0.0, 0.0]}))
        found[kind] = p[0] - p[1]
    assert abs(found[None]) < 0.1 and abs(found["node"]) < 0.1 and found["missing"] > 0.9

