"""Pair columns: derived split candidates computed from two raw features."""

from __future__ import annotations

import json

import numpy as np
import pytest

from repleafgbm.core.split_pairs import SplitPairs

X = np.array([[1.0, 2.0, 0.0], [3.0, np.nan, 4.0], [-2.0, 5.0, 1e-13]])


def test_columns_follow_their_definitions():
    pairs = SplitPairs(["diff", "prod", "ratio", "ratio"], [0, 0, 0, 1], [1, 1, 2, 0])
    got = pairs.compute(X)
    assert got.shape == (3, 4) and got.dtype == np.float64 and got.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(got[:, 0], [-1.0, np.nan, -7.0])
    np.testing.assert_array_equal(got[:, 1], [2.0, np.nan, -10.0])
    # A denominator of (almost) zero is missing, not infinite.
    np.testing.assert_array_equal(got[:, 2], [np.nan, 0.75, np.nan])
    np.testing.assert_array_equal(got[:, 3], [2.0, np.nan, -2.5])


def test_overflow_becomes_missing_without_a_warning(recwarn):
    big = np.array([[1e200, 1e200], [1.0, 2.0]])
    got = SplitPairs(["prod"], [0], [1]).compute(big)
    np.testing.assert_array_equal(got[:, 0], [np.nan, 2.0])
    assert not recwarn.list


def test_rows_are_independent_so_train_and_predict_agree():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(200, 5))
    pairs = SplitPairs(["diff", "prod", "ratio"], [0, 1, 2], [3, 4, 0])
    full = pairs.compute(data)
    np.testing.assert_array_equal(full[17:18], pairs.compute(data[17:18]))


def test_json_round_trip_and_subset():
    pairs = SplitPairs(["diff", "prod", "ratio"], [0, 1, 2], [2, 2, 1])
    again = SplitPairs.from_dict(json.loads(json.dumps(pairs.to_dict())))
    np.testing.assert_array_equal(again.compute(X), pairs.compute(X))
    np.testing.assert_array_equal(pairs.take([2, 0]).compute(X), pairs.compute(X)[:, [2, 0]])
    assert len(pairs) == 3 and len(pairs.take([])) == 0
    assert pairs.take([]).compute(X).shape == (3, 0)


def test_weighted_sum():
    pairs = SplitPairs(["sum", "diff"], [0, 0], [1, 1], weights=[[0.5, -2.0], [1.0, 1.0]])
    np.testing.assert_array_equal(pairs.compute(X)[:, 0], [-3.5, np.nan, -11.0])
    again = SplitPairs.from_dict(json.loads(json.dumps(pairs.to_dict())))
    np.testing.assert_array_equal(again.compute(X), pairs.compute(X))
    np.testing.assert_array_equal(pairs.take([0]).compute(X)[:, 0], pairs.compute(X)[:, 0])


def test_names_are_readable():
    weights = [[1, 1]] * 3 + [[0.5, -2]]
    pairs = SplitPairs(["diff", "prod", "ratio", "sum"], [0, 1, 2, 0], [2, 2, 1, 1], weights)
    assert pairs.names(["a", "b", "c"]) == ["a - c", "b * c", "c / b", "0.5*a + -2*b"]


@pytest.mark.parametrize(
    "op, left, right",
    [(["max"], [0], [1]), (["diff"], [0, 1], [1]), (["diff"], [-1], [1])],
)
def test_bad_definitions_are_rejected(op, left, right):
    with pytest.raises(ValueError):
        SplitPairs(op, left, right)


def test_pair_columns_hold_no_negative_zero():
    """0 * -3 is -0.0. Next to 0.0 it made the sign of a threshold at zero depend on the
    sort, so two equal fits could save different files, and the native binning gave up."""
    X = np.random.default_rng(0).integers(-3, 4, size=(200, 2)).astype(float)
    pairs = SplitPairs(["prod", "diff", "ratio", "sum"], [0] * 4, [1] * 4, np.full((4, 2), -0.5))
    out = pairs.compute(X)
    assert (out == 0).any(axis=0).all()
    assert not np.signbit(out[out == 0]).any()
