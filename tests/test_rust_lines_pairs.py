"""Byte parity of the optional line and pair kernels, including the saved model."""

import pickle

import numpy as np
import pytest

from repleafgbm import RepLeafRegressor
from repleafgbm.backends import NumPySplitBackend, RustSplitBackend
from repleafgbm.core.linear_terms import LinearSteps, LinearTerms
from repleafgbm.core.split_pairs import SplitPairs
from repleafgbm.core.splitter import Splitter

native = pytest.importorskip("repleafgbm_native")


def trace(monkeypatch, name):
    kernel = getattr(native, name, None)
    if kernel is None:
        pytest.skip(f"extension predates {name}")
    calls = []

    def traced(*args):
        result = kernel(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(native, name, traced)
    return calls


def test_line_terms_and_moves(monkeypatch):
    calls = trace(monkeypatch, "linear_steps")
    rng = np.random.default_rng(382)
    for i, bins in enumerate([1, 2, 7, 16, 31, 127, 128, 129, 256, 511, 1024]):
        n, m = 1301, 8 if i % 2 else 27
        x = rng.normal(size=(n, m))
        x[:, 2] = rng.integers(-2, 3, n)
        x[:, 3:5] = -0., np.nan
        x[::27, 5] = np.inf
        x[::19, 6] = -np.inf
        x[::13, 1] = np.nan
        x[:, -1] = x[:, 0]
        h = rng.uniform(0.01, 3, n)
        h[::9] = 0
        g = h * (x[:, 0] + x[:, 2] + np.nan_to_num(x[:, 1]) + rng.normal(size=n))
        rows = rng.permutation(n)[:900]

        def run(backend):
            terms = LinearTerms()
            lines = LinearSteps(x, np.arange(m), 24, .1, i % 3, bins, backend)
            move = lines.step(0, g, h, rows, terms)
            return move.tobytes(), pickle.dumps(terms), terms.n_terms

        with np.errstate(all="ignore"):
            ref = run(NumPySplitBackend())
            assert run(RustSplitBackend()) == ref, bins
        if bins >= 16:
            assert ref[2] > 0
    assert calls == [True] * 11


def test_pair_thresholds_and_bins(monkeypatch):
    calls = trace(monkeypatch, "bin_extra_columns")
    rng = np.random.default_rng(125)
    x = rng.normal(size=(10007, 8))
    x[:, 2] = rng.integers(0, 17, len(x))
    x[:, 3] = -0.
    x[:, 4] = np.nan
    x[::11, 0] = np.nan
    x[::7, 1] = np.inf
    x[::17, 1] = -np.inf
    x[::19, 1] = 1e-12
    x[::23, 1] = np.nextafter(1e-12, 1.)
    # Values one ulp apart share the upper bits of the sort key.
    x[:, 5] = 1. + rng.integers(5, size=len(x)) * np.spacing(1.)
    x[:, 7] = 1.
    pairs = SplitPairs(["diff", "prod", "ratio", "sum"] * 4, np.repeat([0, 2, 4, 7], 4),
                       np.repeat([1, 3, 7, 5], 4), rng.normal(size=(16, 2)))
    for bins in [1, 2, 16, 17, 18, 127, 256, 1025, 12000]:
        raw = x[:, 6:]
        ref = Splitter(raw, max_bins=bins)
        rust = Splitter(raw, max_bins=bins, backend=RustSplitBackend())
        columns = pairs.compute(x)
        ref.set_extra_columns(columns)
        rust.set_extra_columns(columns)
        assert ref.binned.tobytes() == rust.binned.tobytes()
        assert [t.tobytes() for t in ref.thresholds] == [t.tobytes() for t in rust.thresholds]
    assert calls == [True] * 9


@pytest.mark.parametrize("ratio,steps", [(.5, 1), (.8, 9), (1., 20)])
def test_saved_lines_and_pairs(monkeypatch, tmp_path, ratio, steps):
    rng = np.random.default_rng(122)
    x = rng.normal(size=(947, 12))
    y = x[:, 0] + x[:, 1] * x[:, 2] + (x[:, 3] > x[:, 4])
    x[::13, 2] = np.nan
    w = rng.uniform(size=len(y))
    w[::8] = 0.

    def fit(path):
        model = RepLeafRegressor(
            split_backend="rust", grow_policy="oblivious", leaf_model="constant",
            random_state=33, max_depth=4, n_estimators=5, max_bins=129, min_samples_leaf=steps,
            l2_leaf=steps - 1., subsample=.55 + ratio * .4, subsample_freq=1,
            colsample_bytree=ratio, level_cat_subsets=True, linear_steps=steps, split_pairs=ratio,
        ).fit(x, y, sample_weight=w)
        model.save_model(path)
        return model.predict(x).tobytes(), {p.name: p.read_bytes() for p in path.iterdir()}

    lines = trace(monkeypatch, "linear_steps")
    pairs = trace(monkeypatch, "bin_extra_columns")
    got = fit(tmp_path / "new")
    assert lines == pairs == [True] * 5
    monkeypatch.delattr(native, "linear_steps")
    monkeypatch.delattr(native, "bin_extra_columns")
    assert got == fit(tmp_path / "fallback")


def test_zero_gain_ties_at_live_cutoff(monkeypatch):
    # The last feature starts orthogonal to the gradient, but correlates with
    # the first line. Its tie with the constant columns must exclude it.
    calls = trace(monkeypatch, "linear_steps")
    x = np.zeros((800, 34))
    x[:, 0] = np.tile([1, 1, 1, 1, -1, -1, -1, -1], 100)
    x[:, -1] = np.tile([1, 1, 1, -1, 1, -1, -1, -1], 100)
    g = x[:, 0] - .5 * x[:, -1]

    def path(backend):
        terms = LinearTerms()
        lines = LinearSteps(x, np.arange(34), 20, .1, 0., backend=backend)
        lines.step(0, g, np.ones_like(g), np.arange(640), terms)
        return terms.feature

    expected = path(NumPySplitBackend())
    assert expected == [0] * 20
    assert path(RustSplitBackend()) == expected
    assert calls == [True]


def test_line_fallback(monkeypatch):
    calls = trace(monkeypatch, "linear_steps")
    rng = np.random.default_rng(725)
    x = rng.normal(size=(1200, 4))
    rows = np.arange(900)

    def run(backend, grad):
        terms = LinearTerms()
        lines = LinearSteps(x, np.arange(4), 10, .1, 1., backend=backend)
        move = lines.step(0, grad, np.ones(len(x)), rows, terms)
        return move.tobytes(), {k: v.tobytes() for k, v in terms.to_arrays().items()}

    g = x[:, 0]
    old = np.setbufsize(128)
    try:
        assert run(RustSplitBackend(), g) == run(NumPySplitBackend(), g)
    finally:
        np.setbufsize(old)
    assert calls == []
    with np.errstate(over="ignore", invalid="ignore"):
        huge = g * 1e155
        assert run(RustSplitBackend(), huge) == run(NumPySplitBackend(), huge)
    assert calls == [False]
