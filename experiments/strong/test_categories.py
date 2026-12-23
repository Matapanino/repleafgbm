"""Tests of the column study and of the three states of a category (lane categories)."""
import ctypes
from pathlib import Path

import numpy as np
import pytest

import lab
from arms_c1 import L
from arms_f2 import BASE

SETS = dict(BASE, sym_cat=1, cat_min_group=10)
ON = dict(cat_trust=2, cat_freq=1, cross=20)
Q = dict(rounds=25, patience=99)


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return lab.build(tmp_path_factory.mktemp("b"))


def data(n, seed, levels=(40, 5, 5), kind="level"):
    r = np.random.default_rng(seed)
    X = np.column_stack([*(r.integers(0, k, n) for k in levels), r.normal(size=(n, 3))]).astype(float)
    cat = np.r_[np.ones(len(levels), np.uint8), np.zeros(3, np.uint8)]
    e = np.random.default_rng(1).normal(size=5000)
    a = X[:, :3].astype(int)
    y = {"level": lambda: e[a[:, 0]], "none": lambda: 0.0, "pair": lambda: 1.5 * e[100 + 5 * a[:, 1] + a[:, 2]] - 0 * X[:, 0], "slope": lambda: 1.5 * e[a[:, 1]] * X[:, 3], "order": lambda: a[:, 0] / 12.0}[kind]()
    return X, y + 0.5 * X[:, 4] + 0.7 * r.normal(size=n), cat


def study(X, y, cat, ntr, task="regression", k=1, seed=0, most=20, parts=6):
    return lab.study_categories(X, y, cat, ntr, task, k, seed, most, parts)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_labels_after_the_training_rows_are_never_read(task):
    X, y, cat = data(600, 0)
    y = y if task == "regression" else (y > 0) * 1.0 if task == "binary" else np.digitize(y, [-0.5, 0.5]) * 1.0
    a = study(X, y, cat, 400, task, 3)
    y[400:] = 0
    b = study(X, y, cat, 400, task, 3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1], equal_nan=True) and a[2] == b[2]


@pytest.mark.parametrize("levels", [3, 40, 200])
def test_shuffled_labels_carry_no_evidence(levels):
    # a statistic that contained the row's own label would show strong evidence here, most of all with two rows per level
    z = [study(*data(400, s, (levels, 5, 5), "none"), 400, most=0)[0][0] for s in range(40)]
    finite = np.array([v for v in z if np.isfinite(v)] + [-1.0])
    assert np.mean(np.array(z) >= 2) <= 0.05 and finite.mean() < 0.3


def test_useless_pairs_are_rarely_chosen():
    r = np.random.default_rng(0)
    found = [study(np.c_[r.integers(0, 6, (400, 12)), r.normal(size=(400, 4))].astype(float), r.normal(size=400), np.r_[np.ones(12, np.uint8), np.zeros(4, np.uint8)], 400)[2] for _ in range(25)]
    assert sum(len(f) for f in found) <= 2


def test_finds_levels_pairs_and_slopes_per_level():
    assert study(*data(400, 1), 400)[0][0] > 4
    assert (1, 2) in study(*data(800, 1, kind="pair"), 800)[2]
    assert (1, 3) in study(*data(800, 1, kind="slope"), 800)[2]
    assert (1, 3) not in study(*data(800, 1, kind="slope"), 800, parts=0)[2]


def test_codes_in_order_are_left_a_number(dll):
    X, y, cat = data(900, 2, kind="order")
    f = lab.fit(dll, X, y, cat, 500, 200, "regression", **SETS, **ON, **Q)
    assert f["cat_state"][0] == 3 and f["cat_state"][3:] == [0, 0, 0]


def test_the_states_are_what_they_say(dll, monkeypatch):
    X, y, cat = data(900, 3)
    run = lambda c, **p: lab.fit(dll, X, y, np.array(c, np.uint8), 500, 200, "regression", **{**SETS, **p, **Q})["raw"]  # noqa: E731
    assert np.array_equal(run([2, 2, 2, 0, 0, 0]), run(cat, cat_min_group=1))
    assert np.array_equal(run([3, 3, 3, 0, 0, 0]), run(cat, sym_cat=0))
    assert not np.array_equal(run([2, 2, 2, 0, 0, 0]), run(cat))


@pytest.mark.parametrize("base", [SETS, L])
def test_tables_without_categories_do_not_change(dll, base):
    X, y, _ = data(900, 4)
    a, b = (lab.fit(dll, X, y, np.zeros(6, np.uint8), 500, 200, "regression", **base, **p, **Q)["raw"] for p in ({}, ON))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_odd_columns_survive(dll, task):
    r = np.random.default_rng(5)
    X, y, cat = data(700, 5, (300, 5, 5))
    X[:, 1] = np.nan                                   # nothing known
    X[r.random(700) < 0.3, 2] = np.nan
    X[400:, 0] = np.where(r.random(300) < 0.5, 900, X[400:, 0])  # levels no training row has
    X = np.column_stack([X, np.arange(700.0), np.zeros(700)])    # a name per row, a constant
    cat = np.r_[cat, 1, 1].astype(np.uint8)
    y = y if task == "regression" else (y > 0) * 1.0 if task == "binary" else np.digitize(y, [-0.5, 0.5]) * 1.0
    f = lab.fit(dll, X, y, cat, 400, 150, task, 3, **SETS, **ON, **Q)
    assert np.isfinite(f["raw"]).all() and f["cat_state"][0] == 2 and f["cat_state"][6] != 2


def test_input_is_not_changed(dll):
    X, y, cat = data(700, 6)
    before = X.copy(), y.copy(), cat.copy()
    lab.fit(dll, X, y, cat, 400, 150, "regression", **SETS, **ON, **Q)
    assert all(np.array_equal(a, b) for a, b in zip(before, (X, y, cat)))


def test_what_single_columns_explain_is_no_cross():
    # low noise makes small errors of the additive fit significant; they must not pass as pairs
    r, e, n = np.random.default_rng(0), np.random.default_rng(1).normal(size=5000), 5000
    X = np.column_stack([*(r.integers(0, k, n) for k in (2, 5, 20, 150)), r.normal(size=(n, 3))]).astype(float)
    y = sum(0.5 * e[200 * j + X[:, j].astype(int)] for j in range(4)) + np.sin(2 * X[:, 4]) + X[:, 5] ** 2 / 2 + (X[:, 6] > 0) + 0.2 * r.normal(size=n)
    assert study(X, y, np.r_[np.ones(4, np.uint8), np.zeros(3, np.uint8)], n)[2] == []
