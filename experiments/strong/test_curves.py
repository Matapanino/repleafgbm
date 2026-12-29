"""Tests of the curve and level steps (``glm_hinge``, ``glm_cat``)."""

import lab
import numpy as np
import pytest
import toys

CUR = dict(glm_hinge=5, glm_bent=0.95, glm_duel=0.9)
BASE = toys.BASES["S_full_node"]
ONE = dict(BASE, rounds=1, lr=0.0, glm=1, glm_rate=1.0, glm_pairs=0, node_line=0)  # one step of the linear round and no tree


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return lab.build(tmp_path_factory.mktemp("new"))


def fit(dll, X, y, cat=None, task="regression", k=1, ntr=600, **kw):
    return lab.fit(dll, X, y, np.zeros(X.shape[1], np.uint8) if cat is None else cat, ntr, 200, task, k, **kw)


@pytest.mark.parametrize("kind", ["cats", "missing", "b_mixed", "m_mixed"])
@pytest.mark.parametrize("arm", ["S_full_node", "L_full_node"])
def test_every_task_learns(dll, kind, arm):
    q, _, f = toys.run(dll, kind, 400, 0, dict(toys.BASES[arm], **CUR, glm_cat=1))
    assert np.isfinite(f["raw"]).all() and f["valid"] < 0.95 * f["curve"][0]
    assert (f["curve_share"] > 0 or not kind.endswith("mixed")) and (f["level_share"] > 0) == (kind == "cats")  # cats and missing hold nothing bent


def test_one_curve_takes_a_bend_that_no_line_can(dll):
    r = np.random.default_rng(0)
    X = r.normal(size=(1500, 3))
    y = np.abs(X[:, 0]) + 0.05 * r.normal(size=1500)
    line, curve = fit(dll, X, y, **ONE), fit(dll, X, y, **ONE, **CUR)
    assert line["valid"] > 0.9 * y.std() and curve["valid"] < 0.35 * y.std()
    assert curve["curve_share"] == 1


def test_a_step_is_left_to_the_trees_and_a_line_stays_a_line(dll):
    r = np.random.default_rng(1)
    X = r.normal(size=(1500, 3))
    step, line = 1.0 * (X[:, 0] > 0.4), X[:, 0]
    f = fit(dll, X, step + 0.1 * r.normal(size=1500), **ONE, **CUR)
    assert f["glm_kept"] == 0
    f = fit(dll, X, line + 0.5 * r.normal(size=1500), **ONE, **CUR)
    assert f["glm_kept"] == 1 and f["curve_share"] == 0


def test_levels_are_learned_and_unknown_or_missing_levels_get_no_effect(dll):
    r = np.random.default_rng(2)
    c = r.integers(0, 20, 1500).astype(float)
    X, cat = np.c_[c, r.normal(size=1500)], np.array([1, 0], np.uint8)
    y = np.sin(7.3 * c) + 0.05 * r.normal(size=1500)
    X[1000:1100, 0], X[1100:1200, 0] = np.nan, 77.0
    f = fit(dll, X, y, cat, **ONE, glm_cat=1)
    assert f["level_share"] == 1 and f["valid"] < 0.35 * y.std()
    assert np.allclose(f["raw"][400:600], f["raw"][400]) and abs(f["raw"][400, 0] - y[:600].mean()) < 0.1


def test_labels_after_train_are_never_read(dll):
    X, y, cat, task = toys.world("cats", 900, np.random.default_rng(3))
    z = y.copy()
    z[800:] = 1e6
    kw = dict(BASE, **CUR, glm_cat=1, sym_cat=1, cat_min_group=10, rounds=30, patience=99)
    assert np.array_equal(fit(dll, X, y, cat, **kw)["raw"], fit(dll, X, z, cat, **kw)["raw"])


def test_columns_with_few_values_or_only_categories(dll):
    r = np.random.default_rng(4)
    X = np.c_[r.integers(0, 2, 1200), r.integers(0, 3, 1200), np.zeros(1200)].astype(float)
    y = X[:, 0] + (X[:, 1] == 1) + 0.3 * r.normal(size=1200)
    for cat in ([0, 0, 0], [1, 1, 1]):
        f = fit(dll, X, y, np.array(cat, np.uint8), **{**BASE, **CUR, "glm_cat": 1, "rounds": 100})
        assert np.isfinite(f["raw"]).all() and f["valid"] < 0.36
