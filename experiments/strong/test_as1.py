"""Synthetic checks for the two as1 runs."""

from pathlib import Path

import bench
import lab
import numpy as np
import pytest
from arms_final import RECIPE


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return lab.build(tmp_path_factory.mktemp("as1"))


def stump(dll, x, y, cat, **opts):
    params = dict(symmetric=1, sym_cat=1, max_depth=1, min_data=1, lr=1, rounds=1)
    return lab.fit(dll, x, y, cat, len(x) - 100, 50, "regression", **(params | opts))


def test_shuffle(dll):
    x = np.tile(np.arange(300.0), 4)[:, None]
    x[::13] = np.nan
    x[-1] = 500
    orig = x.copy()
    shuffled = lab.shuffle_codes(x, [1], 3)
    assert not np.array_equal(x, shuffled, equal_nan=True)
    np.testing.assert_equal(np.isnan(shuffled), np.isnan(x))
    y = np.nan_to_num(shuffled[:, 0]) > 250
    a = stump(dll, x, y, [1], cat_shuffle=1, seed=3)
    b = stump(dll, shuffled, y, [1], seed=3)
    np.testing.assert_equal(a["raw"], b["raw"])
    np.testing.assert_equal(x, orig)


@pytest.mark.parametrize("minimum", [1, 1000])
@pytest.mark.parametrize("symmetric", [0, 1])
def test_missing_only(dll, minimum, symmetric):
    c = np.tile([np.nan, 0.0], 200)
    r = stump(
        dll, c[:, None], np.isnan(c), [1], miss_alone=1, symmetric=symmetric, cat_min_group=minimum
    )
    assert r["raw"][0] > 0.98 and r["raw"][1] < 0.02


def test_missing_right(dll):
    c = np.tile([np.nan, 0.0, 1.0, 2.0], 100)
    r = stump(dll, c[:, None], c == 0, [1], miss_alone=1, cat_max=1, cat_min_group=1)
    assert r["split_counts"]["miss_right"] == 1
    assert r["raw"][1] > 0.98 and r["raw"][0] < 0.02


@pytest.mark.parametrize("levels", [250, 321])
def test_all_levels(dll, levels):
    c = np.tile(np.arange(levels, dtype=float), 12)
    c[::17] = np.nan
    c[-4:] = [0, 1, np.nan, 999]
    y = (c % 3 == 0) | np.isnan(c)
    r = stump(dll, c[:, None], y, [1], cat_all=1, subsample=0.8)
    assert r["split_counts"]["all"] == 1
    np.testing.assert_equal(r["raw"][-4:, 0] > 0.5, [True, False, True, False])
    # No repeated level: the held-out sample cannot confirm the apparent perfect fit.
    c = np.arange(700.0)
    y = c % 2
    r = stump(dll, c[:, None], y, [1], cat_all=1, subsample=0.8)
    assert r["leaves"] == 1


def test_direction(dll):
    x = np.random.default_rng(3).normal(size=(4000, 2))
    y = x[:, 0] > 2 * x[:, 1]
    r = stump(dll, x, y, [0, 0], dir_learn=1, ob_num=1, ob_ops=2)
    assert r["split_counts"]["dir"] == 1
    assert np.mean((r["raw"][:, 0] > 0.5) == y[-100:]) > 0.95


def test_sum(dll):
    x = np.random.default_rng(8).normal(size=(4000, 3))
    u = x.sum(axis=1)
    y = u + (u > 0)
    for n in [2, 3]:
        r = stump(
            dll, x[:, :n], y, [0] * n, line_sum=1, glm=3, glm_full=1, glm_rate=0.1, subsample=0.8
        )
        assert r["split_counts"]["sum"] == (n == 3)
        if n == 3:
            assert np.mean((r["raw"][:, 0] > 0.5) == (u[-100:] > 0)) > 0.9


def test_keep_last(dll):
    x = np.tile([0.0, 1.0], 250)
    y = x.copy()
    y[-100:] = 1 - y[-100:]
    p = dict(rounds=5, lr=0.3, patience=1)
    a = stump(dll, x[:, None], y, [0], **p)
    b = stump(dll, x[:, None], y, [0], **p, keep_last=1)
    assert a["best_round"] == 1 and b["best_round"] == 5
    assert b["raw"][1] > a["raw"][1] and b["valid"] == b["curve"][-1]


@pytest.mark.parametrize("family", ["lab", "catboost", "repleaf"])
def test_refit(monkeypatch, family):
    calls = []

    def fake(*args):
        p = args[-1]
        calls.append(p)
        return np.zeros((len(args[0]) - args[3], 1)), 4

    monkeypatch.setitem(bench.RIVALS, family, fake)
    monkeypatch.setattr(bench, "_FITS", {})
    bench.fit_refit(
        np.zeros((60, 1)),
        np.zeros(60),
        [0],
        30,
        10,
        "regression",
        1,
        0,
        dict(member=[family, {}], stretch=1.5, keep_last=1),
    )
    assert calls[0] == {}
    key, value = {
        "lab": ("keep_last", 1),
        "catboost": ("use_best_model", False),
        "repleaf": ("early_stopping_rounds", None),
    }[family]
    assert calls[1][key] == value


def test_arms(dll, monkeypatch):
    from arms_as1 import ARMS

    assert len(ARMS) == 9 and ARMS[0] == ("order", "lab", RECIPE)
    assert all(f == "lab" and p["cat_shuffle"] for _, f, p in ARMS[1:])
    rng = np.random.default_rng(4)
    x = np.c_[rng.normal(size=(800, 5)), np.arange(800) % 300]
    y = x[:, :3].sum(axis=1) + x[:, 5] % 2
    monkeypatch.setattr(bench, "_DLL", dll)
    monkeypatch.setattr(bench, "load", lambda _: (x, y, np.arange(6) == 5))
    calls = []
    original = lab.fit

    def record(*args, **params):
        calls.append(params)
        return original(*args, **params)

    monkeypatch.setattr(lab, "fit", record)
    arms = [(a, f, p | dict(rounds=6)) for a, f, p in ARMS]
    rows = bench.cell(("toy", "regression", 2, arms))
    assert all("split_counts" in r and r["many"] for r in rows), rows
    assert calls == [p | dict(seed=2, n_classes=1) for _, _, p in arms]
    # Jobs with just a challenger must carry the same metadata and produce the same fit.
    solo = bench.cell(("toy", "regression", 2, arms[-1:]))[0]
    assert solo["many"]
    assert all(solo[k] == rows[-1][k] for k in ("valid", "test", "rounds", "split_counts"))


def test_relabelled_for_every_arm(monkeypatch):
    x = np.c_[np.arange(400) % 300, np.arange(400.0)]
    cat = np.array([True, False])
    monkeypatch.setattr(bench, "load", lambda _: (x, x[:, 1], cat))
    seen = []
    monkeypatch.setitem(bench.RIVALS, "spy", lambda X, y, cat, ntr, nva, *_: (seen.append(X.copy()), (y[ntr:, None], 1))[1])
    arms = [("a", "spy", {}), ("b", "spy", {"@relabel": True}), ("c", "spy", {})]
    assert not any("error" in r for r in bench.cell(("toy", "regression", 2, arms)))
    bench.cell(("toy", "regression", 2, arms[:1]))
    np.testing.assert_array_equal(seen[0], seen[1])
    np.testing.assert_array_equal(seen[0], seen[2])
    np.testing.assert_array_equal(seen[0], lab.shuffle_codes(seen[3], cat, 2))
    assert (seen[0][:, 0] != seen[3][:, 0]).any() and (seen[0][:, 1] == seen[3][:, 1]).all()


def test_many_without_base(dll, monkeypatch):
    x = np.arange(500.0)[:, None]
    monkeypatch.setattr(bench, "_DLL", dll)
    monkeypatch.setattr(bench, "load", lambda _: (x, x[:, 0] % 3, np.array([True])))
    arms = [("order", "lab", dict(rounds=1)), ("miss", "lab", dict(rounds=1, cat_shuffle=1))]
    rows = bench.cell(("toy", "regression", 2, arms))
    assert all(r["many"] and "split_counts" in r for r in rows)


def test_class_only_outside_training(dll, monkeypatch):
    x = np.arange(300.0)[:, None]
    y = np.arange(300) % 2
    y[200::3] = 2
    monkeypatch.setattr(bench, "_DLL", dll)
    monkeypatch.setattr(bench, "load", lambda _: (x, y, np.array([False])))
    monkeypatch.setattr(bench, "split", lambda *_: np.split(np.arange(300), [200, 250]))
    arms = [("base", "lab", dict(rounds=2, cat_shuffle=1))]
    row, = bench.cell(("toy", "multiclass", 2, arms))
    assert "error" not in row and row["guess"] == np.log(3)
    assert np.isfinite([row["valid"], row["test"]]).all() and not row["many"]


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_labels(dll, task):
    from arms_as1 import ARMS

    rng = np.random.default_rng(1)
    x = np.c_[rng.normal(size=(2000, 5)), np.arange(2000) % 300, np.arange(2000) % 3]
    x[::8, -1] = np.nan
    z = x[:, :3].sum(axis=1) + (x[:, 5] % 2)
    y = {"regression": z, "binary": z > 0, "multiclass": np.digitize(z, [-1, 1])}[task]
    for _, _, p in ARMS:

        def run(t, p=p):
            return lab.fit(
                dll,
                x,
                t,
                np.arange(7) >= 5,
                1600,
                200,
                task,
                n_classes=3,
                **(p | dict(keep_last=1, rounds=5)),
            )

        a = run(y)
        for sl in [slice(1600, 1800), slice(1800, None)]:
            changed = y.copy()
            changed[sl] = rng.permutation(y[sl])
            b = run(changed)
            np.testing.assert_equal(a["raw"], b["raw"])
            np.testing.assert_equal(a["importance"], b["importance"])
            assert a["split_counts"] == b["split_counts"]


def test_out_of_bag_veto(dll):
    # Singletons inflate training gain. The noisy number wins on held-out rows.
    rng = np.random.default_rng(17)
    y = rng.integers(2, size=4000)
    c = np.where(rng.random(len(y)) < 0.7, y, np.arange(len(y)) + 2)
    x = y ^ (rng.random(len(y)) < 0.08)
    opts = dict(cat_all=1, subsample=0.8)
    alone = stump(dll, c[:, None], y, [1], **opts)
    both = stump(dll, np.c_[x, c], y, [0, 1], **opts)
    assert alone["split_counts"]["all"] == 1
    assert both["split_counts"]["all"] == 0
    np.testing.assert_equal(both["raw"][:, 0] > 0.5, x[-100:])


def test_controls(dll):
    x = np.random.default_rng(3).normal(size=(4000, 2))
    y = x[:, 0] > 2 * x[:, 1]
    opts = dict(dir_learn=2, ob_num=1, ob_ops=2)
    assert stump(dll, x, y, [0, 0], **opts)["split_counts"]["dir"] == 1
    assert stump(dll, x, y, [0, 0], seed=1, **opts)["split_counts"]["dir"] == 0
    x = np.random.default_rng(8).normal(size=(4000, 3))
    u = x.sum(axis=1)
    opts = dict(line_sum=2, glm=3, glm_full=1, glm_rate=0.1, subsample=0.8)
    for seed, hits in [(0, 0), (3, 1)]:
        r = stump(dll, x, u + (u > 0), [0] * 3, seed=seed, **opts)
        assert r["split_counts"]["sum"] == hits


@pytest.mark.parametrize("family", ["lab", "catboost", "repleaf"])
def test_actual_refit(dll, monkeypatch, family):
    monkeypatch.setattr(bench, "_DLL", dll)
    monkeypatch.setattr(bench, "_FITS", {})
    monkeypatch.setattr(bench, "ROUNDS", 20)
    x = np.tile([0.0, 1.0], 200)[:, None]
    y = x[:, 0].copy()
    y[240:320] = 1 - y[240:320]
    args = x, y, np.array([False]), 240, 80, "regression", 1, 0
    p = dict(member=[family, {}], stretch=20)
    a, best, _ = bench.fit_refit(*args, p)
    b, last, info = bench.fit_refit(*args, p | dict(keep_last=1))
    assert best == 1 and last == info["asked"] == 20
    np.testing.assert_equal(a[:80], b[:80])
    assert b[-1] > a[-1]


def test_first_tree_draws(tmp_path):
    from arms_as1 import ARMS

    # Observe the sample, original pairs and final RNG state in a test-only build.
    source = Path(lab.__file__).with_suffix(".cpp").read_text()
    marker = "grow(cnt); prune();"
    trace = tmp_path / "draws"
    probe = f"""
        std::ofstream log(R"({trace})");
        for (int i = 0; i < ntr; i++) if (inbag[i]) log << i << ' ';
        log << std::endl;
        for (int j = 0; j < M; j++) for (int f : pjf[j]) log << f << ' ';
        log << std::endl << rng.s << std::endl << extra.s;
    """
    dll = lab.build(tmp_path, "#include <fstream>\n" + source.replace(marker, marker + probe))
    x = np.random.default_rng(9).normal(size=(700, 6))
    y = x[:, :3].sum(axis=1)
    draws = {}
    for name, _, p in ARMS:
        lab.fit(dll, x, y, np.zeros(6, bool), 500, 100, "regression", **(p | dict(rounds=1)))
        rows, pairs, state, extra = trace.read_text().splitlines()
        assert len(rows.split()) == 400 and len(pairs.split()) == 12
        draws[name] = rows, pairs, state, extra
    assert all(d[:3] == draws["base"][:3] for d in draws.values())
    assert draws["dir0"][3] != draws["base"][3]


def test_direction_with_opposite_node_slopes(dll):
    # First cut on the sign. The next direction is common but its effects cancel across nodes.
    x = np.random.default_rng(21).normal(size=(5000, 3))
    x[:, 0] = np.sign(x[:, 0])
    y = x[:, 0] * (5 + np.sign(x[:, 1] + 0.5 * x[:, 2]))
    p = dict(symmetric=1, max_depth=2, ob_num=8, ob_ops=2, rounds=1, lr=1, subsample=0.8)
    r = lab.fit(dll, x, y, [0] * 3, 4000, 500, "regression", dir_learn=1, **p)
    assert r["split_counts"]["dir"] == 1
    assert np.mean(abs(r["raw"][:, 0] - y[-1000:]) < 0.1) > 0.95
