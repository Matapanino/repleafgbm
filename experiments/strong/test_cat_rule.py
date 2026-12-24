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
