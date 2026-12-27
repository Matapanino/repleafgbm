"""Thresholds and bins equal those of the plain NumPy formulas, bit for bit."""

import warnings

import numpy as np
import pytest

from repleafgbm.core.histogram import bin_features, compute_bin_thresholds


def _reference_thresholds(col, max_bins):
    valid = col[~np.isnan(col)]
    if valid.size == 0:
        return np.empty(0)
    uniq = np.unique(valid)
    if uniq.size <= max_bins:
        return (uniq[:-1] + uniq[1:]) / 2.0
    return np.unique(np.quantile(valid, np.linspace(0.0, 1.0, max_bins + 1)[1:-1]))


def _reference_bins(col, t):
    b = np.searchsorted(t, col, side="left")
    b[np.isnan(col)] = len(t) + 1
    return b.astype(np.uint16)


def _columns(n):
    rng = np.random.default_rng(n)
    z = rng.normal(size=n)
    return {
        "normal": z,
        "missing": np.where(rng.random(n) < 0.3, np.nan, z),
        "all missing": np.full(n, np.nan),
        "constant": np.full(n, 3.0),
        "integers": rng.integers(0, 1000, n).astype(float),
        "few values": rng.integers(0, 5, n).astype(float),
        "half zeros": np.where(rng.random(n) < 0.5, 0.0, z),
        "signed zeros": np.where(rng.random(n) < 0.5, 0.0, -0.0) + (rng.random(n) < 0.3),
        "heavy tails": z / rng.normal(size=n),
        "lognormal": np.exp(5 * z),
        "one far away": np.r_[z[:-1], 1e12],
        "huge range": z * 1e307,
        "tiny range": z * 1e-310,
        "large offset": 1e15 + np.round(z * 1000),
    }


@pytest.mark.parametrize("n", [1, 2, 300, 5000, 20000])
@pytest.mark.parametrize("max_bins", [2, 16, 255, 256])
def test_same_bits_as_the_reference(n, max_bins):
    cols = _columns(n)
    X = np.column_stack(list(cols.values()))
    with np.errstate(all="ignore"):
        expected = [_reference_thresholds(c, max_bins) for c in X.T]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = compute_bin_thresholds(X, max_bins=max_bins)
        bins = bin_features(X, got)
        # Rows of a later table: between, beyond, and exactly on the thresholds.
        later = np.full((600, X.shape[1]), np.nan)
        for j, t in enumerate(got):
            just_above = np.nextafter(t[:100], np.inf)
            extra = np.r_[t[:250], just_above, -np.inf, np.inf, -1e300, 1e300, 0.0]
            later[: extra.size, j] = extra
        later_bins = bin_features(np.tile(later, (8, 1)), got)[:600]
    for j, name in enumerate(cols):
        np.testing.assert_array_equal(got[j], expected[j], err_msg=name)
        assert got[j].dtype == np.float64
        np.testing.assert_array_equal(bins[:, j], _reference_bins(X[:, j], got[j]), err_msg=name)
        np.testing.assert_array_equal(
            later_bins[:, j], _reference_bins(later[:, j], got[j]), err_msg=name
        )


@pytest.mark.parametrize("case", ["infinite", "range overflows"])
def test_extreme_values_give_the_reference_thresholds(case):
    x = np.random.default_rng(0).normal(size=5000)
    if case == "infinite":
        x[:40], x[40:80] = np.inf, -np.inf
    else:
        x = np.clip(x, -1.0, 1.0) * 1.7e308
    with np.errstate(all="ignore"):
        t = compute_bin_thresholds(x[:, None])[0]
        np.testing.assert_array_equal(t, _reference_thresholds(x, 256))
        np.testing.assert_array_equal(bin_features(x[:, None], [t])[:, 0], _reference_bins(x, t))


@pytest.mark.parametrize("max_bins", [256, 9])  # midpoints of the values, quantiles
def test_thresholds_hold_no_negative_zero(max_bins):
    """-0.0 and 0.0 tie in the sort, so a saved threshold at zero had a random sign."""
    x = np.random.default_rng(0).choice([-1.0, -0.0, 0.0, 1.0], size=(4000, 20))
    x[:, ::2] *= np.arange(1, 4001)[:, None] % 40
    for t in compute_bin_thresholds(np.c_[x, -np.abs(x)], max_bins=max_bins):
        assert not np.signbit(t[t == 0]).any()
