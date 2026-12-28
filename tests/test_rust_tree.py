"""Whole-tree kernel vs the Python growth loop, including stored gain bits."""

import numpy as np
import pandas as pd
import pytest

from repleafgbm import RepLeafRegressor
from repleafgbm.backends import NumPySplitBackend, RustSplitBackend
from repleafgbm.core.splitter import Splitter
from repleafgbm.core.tree import TreeGrower

native = pytest.importorskip("repleafgbm_native")


@pytest.fixture
def calls(monkeypatch):
    if not hasattr(native, "grow_symmetric"):
        pytest.skip("extension predates whole-tree growth")
    kernel = native.grow_symmetric
    seen = []

    def trace(*args):
        result = kernel(*args)
        seen.append(result is not None)
        return result

    monkeypatch.setattr(native, "grow_symmetric", trace)
    return seen


@pytest.mark.parametrize("policy", ["symmetric", "oblivious"])
def test_tree_and_leaf_order(policy, calls):
    rng = np.random.default_rng(901)
    for i in range(48):
        n = 1201
        x = rng.normal(size=(n, 8))
        x[:, 0] = rng.integers(0, 11, n)
        x[:, 2] = rng.integers(0, 3, n)
        x[:, 3] = 1
        x[rng.random(x.shape) < 0.08] = np.nan
        x[:, 4] = x[:, 1]
        x[:, 5] = np.nan
        g = rng.normal(size=n) + np.nan_to_num(x[:, 0]) % 2 * 3
        h = rng.uniform(0.01, 2, n)
        if i % 6 == 0:
            g, h = np.sign(x[:, 1]).clip(-1, 1), np.ones(n)
            g = np.nan_to_num(g)
        if i == 1:
            x[:] = 1
        rows = rng.permutation(n)[:rng.integers(600, n)]
        features = rng.permutation(8)[:rng.integers(3, 9)] if i % 3 else None
        kw = dict(
            max_bins=[2, 7, 11, 31, 127, 128, 129, 256, 512][i % 9],
            categorical_indices=[0, 2], level_cat_subsets=bool(i % 4),
            min_samples_leaf=int(rng.choice([1, 3, 40])),
            l2=float(rng.choice([0, 0.01, 1, 10])),
            min_data_per_group=int(rng.choice([1, 10, 100])),
            cat_smooth=float(rng.choice([0, 1, 10])),
            max_cat_threshold=int(rng.choice([1, 3, 32])),
        )
        depth = int(rng.integers(1, 10))

        def grow(backend):
            splitter = Splitter(x, backend=backend, **kw)
            return TreeGrower(splitter, max_depth=depth, grow_policy=policy).grow(
                g, h, rows, features
            )

        expected, leaves = grow(NumPySplitBackend())
        before = len(calls)
        actual, got = grow(RustSplitBackend())
        if (features is not None and len(features) == 8
                and not np.array_equal(features, np.arange(8))):
            assert len(calls) == before
        else:
            assert calls[before:] == [True]
        assert actual.to_dict() == expected.to_dict(), i
        for name in ("threshold", "gain"):
            assert getattr(actual, name).tobytes() == getattr(expected, name).tobytes(), i
        assert [r.tobytes() for r in got] == [r.tobytes() for r in leaves], i


@pytest.mark.parametrize("policy", ["symmetric", "oblivious"])
@pytest.mark.parametrize("on", [False, True])
def test_saved_growth(policy, on, calls, monkeypatch, tmp_path):
    rng = np.random.default_rng(73)
    x = rng.normal(size=(1800, 6))
    c = rng.integers(12, size=len(x))
    y = x[:, 0] + x[:, 1] * x[:, 2] + (c % 2)
    df = pd.DataFrame(x, columns=list("abcdef"))
    df["kind"] = pd.Categorical(c)
    df.loc[::17, ["c", "kind"]] = np.nan

    def fit(path):
        model = RepLeafRegressor(
            split_backend="rust", grow_policy=policy, random_state=73, max_depth=6,
            min_samples_leaf=2, leaf_model="constant", n_estimators=6,
            split_pairs=float(on), level_cat_subsets=on, linear_steps=10 if on else 0,
            min_data_per_group=3, colsample_bytree=0.8 if on else 1.,
            subsample=0.8 if on else 1., subsample_freq=1,
        ).fit(df, y)
        model.save_model(path)
        return model.predict(df).tobytes(), {p.name: p.read_bytes() for p in path.iterdir()}

    result = fit(tmp_path / "native")
    assert calls == [True] * 6
    monkeypatch.delattr(native, "grow_symmetric")
    assert result == fit(tmp_path / "loop")


def test_kernel_eligibility(calls):
    class CustomRust(RustSplitBackend):
        pass

    x = np.arange(300., dtype=float)[:, None]
    g = x[:, 0] - 150.

    def grow(backend, grad, bins):
        splitter = Splitter(x, max_bins=bins, backend=backend)
        tree, _ = TreeGrower(splitter, max_depth=2, grow_policy="oblivious").grow(
            grad, np.ones_like(grad)
        )
        return tree.to_dict()

    for backend, grad in ((CustomRust(), g), (RustSplitBackend(), g.astype(np.float32))):
        assert grow(backend, grad, 128) == grow(NumPySplitBackend(), grad, 128)
    old = np.setbufsize(128)
    try:
        assert grow(RustSplitBackend(), g, 128) == grow(NumPySplitBackend(), g, 128)
    finally:
        np.setbufsize(old)
    assert calls == []


def test_numeric_tie_and_delayed_split(calls):
    # Numeric copies of the category win the root tie. One child must wait
    # for a later level to see a feature that varies on its side.
    x = np.repeat([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1],
                   [1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], 16, axis=0).astype(float)
    g = x @ [10., 0., 0., 2., 1.]

    def grow(backend):
        splitter = Splitter(
            x, backend=backend, categorical_indices=[0], min_data_per_group=1,
            level_cat_subsets=True, l2=0.,
        )
        return TreeGrower(splitter, max_depth=3, grow_policy="oblivious").grow(g, np.ones_like(g))

    tree, rows = grow(RustSplitBackend())
    ref, expected = grow(NumPySplitBackend())
    assert tree.feature[:3].tolist() == [1, 4, 3]
    assert tree.left[:3].tolist() == [1, 5, 3]
    assert tree.to_dict() == ref.to_dict()
    assert [r.tobytes() for r in rows] == [r.tobytes() for r in expected]
    assert calls == [True]


def test_overflowing_level_sum(calls):
    # Two finite gains overflow together, then a strict veto adds -inf.
    # NumPy argmax selects the NaN ahead of a finite alternative.
    a, b, d = np.indices((2, 2, 2)).reshape(3, -1)
    c = (1 - a) * d
    x = np.column_stack([a, b, c, d]).astype(float)
    g = (1.8 * (1 - a) * (2 * d - 1) * (2 * b - 1)
         + .2 * (2 * a - 1) + .1 * (2 * b - 1) + .01 * (2 * d - 1)) * 1e153

    def grow(backend):
        splitter = Splitter(x, backend=backend, l2=0.)
        with np.errstate(over="ignore", invalid="ignore"):
            tree, _ = TreeGrower(splitter, max_depth=3, grow_policy="symmetric").grow(
                g, np.full_like(g, .05)
            )
        return tree.to_dict()

    assert grow(RustSplitBackend()) == grow(NumPySplitBackend())
    assert calls == [False]
