"""Dry run of the kernel-side runner on tiny synthetic tables (checks plumbing, not accuracy)."""
import json

import arms_b1
import arms_wave1
import arms_wave2
import arms_wave3
import arms_c1
import arms_c2
import arms_d1
import arms_e1
import arms_e2
import arms_f1
import arms_f2
import arms_i1
import arms_j1
import arms_s1
import arms_v1
import arms_t1
import bench
import lab
import numpy as np
import pytest


@pytest.mark.parametrize("wave", [arms_wave1, arms_wave2, arms_wave3, arms_b1, arms_c1, arms_c2, arms_d1, arms_e1, arms_e2, arms_f1, arms_f2, arms_i1, arms_j1, arms_s1, arms_v1], ids=["w1", "w2", "w3", "b1", "c1", "c2", "d1", "e1", "e2", "f1", "f2", "i1", "j1", "s1", "v1"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_every_arm_runs(tmp_path, monkeypatch, task, wave):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    X[:, 4] = rng.integers(0, 4, 400)
    X[rng.random(400) < 0.1, 0] = np.nan
    X[rng.random(400) < 0.05, 4] = np.nan
    s = np.nan_to_num(X[:, 0]) + X[:, 1] * X[:, 2] + (X[:, 4] == 1)
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-0.5, 0.7]).astype(float)}[task]
    np.savez(tmp_path / "toy.npz", X=X, y=y, cat=np.array([0, 0, 0, 0, 1], bool))
    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "WORK", tmp_path)
    monkeypatch.setattr(bench, "ROUNDS", 25)
    monkeypatch.setattr(bench, "_DLL", lab.build(tmp_path / "build"))
    recs = bench.cell(("toy", task, 0, wave.ARMS))
    bad = [(r["arm"], r["error"]) for r in recs if "error" in r]
    assert not bad, bad[:2]
    assert len(recs) == len(wave.ARMS)
    base = bench.score(task, y, np.zeros((400, 3)) if task == "multiclass" else np.full((400, 1), y.mean() if task == "regression" else 0.0))[0]
    # 240 noisy rows and 25 rounds: only require that no arm diverges and most arms learn.
    assert max(r["valid"] for r in recs) < 1.05 * base, max(recs, key=lambda r: r["valid"])
    assert np.median([r["valid"] for r in recs]) < 0.95 * base
    json.dumps(recs)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_low_rate_reaches_every_arm_named_after_it(task):
    for name, family, params in arms_f1.ARMS:
        if name.endswith("lr025"):
            p = bench.resolve(params, task)
            assert p["learning_rate" if family == "catboost" else "lr"] == 0.025, name


def test_library_bundle_is_importable_and_small(tmp_path):
    import base64
    import zipfile

    import push

    data = push.library_zip(None)
    (tmp_path / "lib.zip").write_bytes(data)
    names = zipfile.ZipFile(tmp_path / "lib.zip").namelist()
    assert "repleafgbm/core/pair_growth.py" in names and not any("__pycache__" in n for n in names)
    assert data == push.library_zip(None), "the bundle must be reproducible"
    assert len(base64.b64encode(data)) < 400_000


def test_team_arms_reuse_fits_and_choose_on_validation_only(monkeypatch):
    """Test labels must not move the race or the weights, and members already fitted are not refitted."""
    r = np.random.default_rng(0)
    ntr, nva, n = 50, 200, 450
    y = r.normal(size=n)
    good, bad = y + 0.3 * r.normal(size=n), y + 1.5 * r.normal(size=n)
    calls = []

    def fake(X, yy, cat, a, b, task, k, seed, p):
        calls.append(p["id"])
        return {"g": good, "b": bad}[p["id"]][a:, None], 7

    monkeypatch.setattr(bench, "fit_lab", fake)
    bench._FITS.clear()
    members = [("lab", {"id": "b"}), ("lab", {"id": "g"})]
    args = (None, None, ntr, nva, "regression", 1, 0)
    out = {}
    for how in ("race", "mean", "weights"):
        raw, _, extra = bench.fit_team(args[0], y, *args[1:], dict(members=members, how=how))
        out[how] = raw, extra["weights"]
    assert calls == ["b", "g"]
    assert out["race"][1] == [0, 1] and out["mean"][1] == [0.5, 0.5] and out["weights"][1][1] > 0.8
    y2 = y.copy()
    y2[ntr + nva:] = 1e6
    raw, _, extra = bench.fit_team(None, y2, *args[1:], dict(members=members, how="weights"))
    assert extra["weights"] == out["weights"][1]


def _spy(monkeypatch, best=9):
    """A trainer that records the rows it was given (column 0 is the row number) and predicts the mean training label."""
    calls = []

    def fake(X, y, cat, a, b, task, k, seed, p):
        calls.append(dict(train=X[:a, 0].astype(int), stop=X[a:a + b, 0].astype(int), rest=X[a + b:, 0].astype(int), y=y.copy(), seed=seed, p=p))
        return np.full((len(X) - a, 1), y[:a].mean()) + X[a:, :1] * 1e-6, p.get("rounds", best)

    monkeypatch.setattr(bench, "fit_lab", fake)
    bench._FITS.clear()
    return calls


def _rows(n=100, task="regression"):
    r = np.random.default_rng(0)
    y = r.normal(size=n) if task == "regression" else (r.random(n) < 0.2).astype(float)
    return np.column_stack([np.arange(n), r.normal(size=n)]), y


def test_a_plain_bag_changes_only_the_seed(monkeypatch):
    calls = _spy(monkeypatch)
    X, y = _rows()
    raw, _, extra = bench.fit_bag(X, y, None, 60, 20, "regression", 1, 3, dict(members=[["lab", {}]], k=3))
    assert [c["seed"] for c in calls] == [3, 103, 203] and extra["member_rounds"] == [9, 9, 9]
    assert all((c["train"] == np.arange(60)).all() for c in calls) and raw.shape == (40, 1)
    bench.fit_bag(X, y, None, 60, 20, "regression", 1, 3, dict(members=[["lab", {}]], k=2))
    assert len(calls) == 3  # the smaller bag is part of the larger one


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_a_rotated_bag_uses_every_labelled_row_and_no_test_row(monkeypatch, task):
    calls = _spy(monkeypatch)
    X, y = _rows(task=task)
    y[80:] = np.nan  # a test label that reached a fit would show in the prediction
    raw, *_ = bench.fit_bag(X, y, None, 60, 20, task, 1, 3, dict(members=[["lab", {}]], k=4, rotate=1))
    assert (calls[0]["train"] == np.arange(60)).all() and (calls[0]["stop"] == np.arange(60, 80)).all()
    assert sorted(np.concatenate([c["stop"] for c in calls])) == list(range(80))
    for c in calls:
        assert len(c["train"]) == 60 and not set(c["train"]) & set(c["stop"]) and (c["rest"] == np.arange(80, 100)).all()
    if task == "binary":
        assert np.ptp([y[c["stop"]].sum() for c in calls[1:]]) <= 1
    assert np.isfinite(raw).all() and np.allclose(raw[:20, 0], y[:60].mean() + np.arange(60, 80) * 1e-6)
    assert np.allclose(raw[20:, 0], np.mean([y[c["train"]].mean() for c in calls]) + np.arange(80, 100) * 1e-6)


def test_a_refit_sees_the_validation_rows_and_reports_the_first_model_on_them(monkeypatch):
    calls = _spy(monkeypatch)
    X, y = _rows()
    y[80:] = np.nan
    raw, last, extra = bench.fit_refit(X, y, None, 60, 20, "regression", 1, 3, dict(member=["lab", {}], stretch=1.2))
    assert (calls[1]["train"] == np.arange(80)).all() and calls[1]["p"] == dict(rounds=11, patience=12) and extra["asked"] == last == 11
    assert np.allclose(raw[:20, 0], y[:60].mean() + np.arange(60, 80) * 1e-6) and np.allclose(raw[20:, 0], y[:80].mean() + np.arange(80, 100) * 1e-6)


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_a_student_never_learns_from_its_own_label_through_the_teacher(monkeypatch, task):
    X, y = _rows(task=task)
    y[80:] = np.nan
    arm = dict(member=["lab", {}], folds=5, share=0.5)
    seen = []
    for flip in (False, True):
        calls = _spy(monkeypatch)
        z = y.copy()
        z[7] = z[7] + 5 if flip and task == "regression" else 1 - z[7] if flip else z[7]
        blocks = bench.parts(np.arange(60), y, task, 5, 3)
        monkeypatch.setattr(bench, "parts", lambda *a, **k: blocks)
        bench.fit_student(X, z, None, 60, 20, task, 1, 3, arm)
        monkeypatch.undo()
        assert len(calls) == 6 and all(not set(c["train"]) & set(b) for c, b in zip(calls, blocks))
        assert all(np.isnan(c["y"][len(c["train"]) + 20:]).all() for c in calls[:5])
        assert np.array_equal(calls[5]["y"][60:80], y[60:80])  # validation labels stay as they are
        seen.append(calls[5]["y"][7] - 0.5 * z[7])
    assert seen[0] == pytest.approx(seen[1], rel=1e-9)


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_soft_label_arms_run(tmp_path, monkeypatch, task):
    test_every_arm_runs(tmp_path, monkeypatch, task, arms_t1)


@pytest.mark.parametrize("family", ["lab", "catboost", "repleaf"])
@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_a_refit_keeps_its_last_rounds_with_the_real_trainers(tmp_path, monkeypatch, family, task):
    r = np.random.default_rng(2)
    X = r.normal(size=(400, 4))
    s = X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * r.normal(size=400)
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-0.5, 0.7]).astype(float)}[task]
    monkeypatch.setattr(bench, "WORK", tmp_path)
    monkeypatch.setattr(bench, "ROUNDS", 60)
    monkeypatch.setattr(bench, "_DLL", lab.build(tmp_path / "build"))
    bench._FITS.clear()
    raw, last, extra = bench.fit_refit(X, y, np.zeros(4, bool), 240, 80, task, 3 if task == "multiclass" else 1, 0, dict(member=[family, dict(arms_s1.BASE if family == "lab" else {})], stretch=1.2))
    assert last >= 0.9 * extra["asked"] and np.isfinite(raw).all() and len(raw) == 160


def _fragile_cell(job):
    import os
    import time

    time.sleep(0.05)
    if job[0] == "bad":
        os._exit(1)
    return [dict(dataset=job[0], seed=job[2], arm=a[0], valid=1.0, test=1.0) for a in job[3]]


def test_a_dying_worker_costs_one_cell_and_records_resume(tmp_path, monkeypatch):
    from functools import partial
    from multiprocessing import get_context

    monkeypatch.setattr(bench, "ProcessPoolExecutor", partial(bench.ProcessPoolExecutor, mp_context=get_context("fork")))
    monkeypatch.setattr(bench, "cell", _fragile_cell)
    monkeypatch.setattr(bench, "WORK", tmp_path)
    monkeypatch.setattr(bench, "DATA", tmp_path / "input")
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "results.jsonl").write_text(json.dumps(dict(dataset="t0", seed=1, arm="x", valid=0.5, test=0.5)) + "\n")
    names = ["t0", "t1", "bad", *(f"t{i}" for i in range(2, 9))]
    bench.run([(n, "regression") for n in names], [1], [("x", "lab", {})], 60, workers=3, parent=parent)
    rows = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert sorted(r["dataset"] for r in rows) == sorted(names)
    assert [r["dataset"] for r in rows if "error" in r] == ["bad"]
    assert next(r for r in rows if r["dataset"] == "t0")["test"] == 0.5


def _slow_cell(job):
    import time

    time.sleep(60 if job[0].startswith("slow") else 0.05)
    return [dict(dataset=job[0], seed=job[2], arm=a[0], valid=1.0, test=1.0) for a in job[3]]


def test_a_run_stops_by_itself_before_the_machine_is_taken_away(tmp_path, monkeypatch):
    import time
    from functools import partial
    from multiprocessing import get_context

    monkeypatch.setattr(bench, "ProcessPoolExecutor", partial(bench.ProcessPoolExecutor, mp_context=get_context("fork")))
    monkeypatch.setattr(bench, "cell", _slow_cell)
    monkeypatch.setattr(bench, "WORK", tmp_path)
    monkeypatch.setattr(bench, "DATA", tmp_path / "input")
    names = ["slow1", "slow2", *(f"t{i}" for i in range(6))]
    start = time.time()
    bench.run([(n, "regression") for n in names], [1], [("x", "lab", {})], 2, workers=3, stop_sec=4)
    assert time.time() - start < 20
    rows = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert sorted(r["dataset"] for r in rows) == names[2:]
    summary = json.loads((tmp_path / "results.summary.json").read_text())
    assert summary["complete"] is False and summary["errors"] == 0


def test_a_cell_gets_its_own_settings_and_its_refit_reuses_the_fit(tmp_path, monkeypatch):
    r = np.random.default_rng(0)
    X = r.normal(size=(500, 3))
    seen = []

    def fake(X, y, cat, ntr, nva, task, k, seed, p):
        seen.append((len(y), p["depth"]))
        return np.zeros((len(y) - ntr, 1)) + p["depth"], 10

    monkeypatch.setitem(bench.RIVALS, "catboost", fake)
    monkeypatch.setattr(bench, "load", lambda name: (X, X[:, 0], np.zeros(3, bool)))
    own = ["catboost", {"@cells": {"a/1": {"depth": 4}, "a/2": {"depth": 7}}}]
    arms = [("C", *own), ("C_refit", "refit", {"member": own, "stretch": 1.2})]
    for seed, depth in ((1, 4), (2, 7)):
        seen.clear()
        out = bench.cell(("a", "regression", seed, arms))
        assert not [o for o in out if "error" in o] and out[1]["asked"] == 12
        assert seen == [(500, depth), (600, depth)]  # the plain fit once, then training + validation rows with copies to stop on


def test_a_positive_target_is_fitted_on_its_logarithm(monkeypatch):
    y = np.exp(np.random.default_rng(0).normal(size=500))
    seen = []

    def fake(X, y, cat, ntr, nva, task, k, seed, p):
        seen.append(y.copy())
        return np.log(np.full((len(y) - ntr, 1), 2.0)), 7

    monkeypatch.setitem(bench.RIVALS, "catboost", fake)
    bench._FITS.clear()
    p = {"member": ["catboost", {}]}
    raw, it, extra = bench.fit_log(np.zeros((500, 1)), y, None, 300, 100, "regression", 1, 0, p)
    assert extra == {"log": True} and it == 7 and np.allclose(seen[0][:300], np.log(y[:300]))
    assert raw[:, 0] == pytest.approx(np.full(200, y[300:400].mean()))  # the best constant multiple of a constant
    bench._FITS.clear()
    raw, it, extra = bench.fit_log(np.zeros((500, 1)), y - 1, None, 300, 100, "regression", 1, 0, p)
    assert extra == {"log": False} and np.allclose(seen[1], y - 1)


def test_search_keeps_the_best_trial_and_treats_it_further(monkeypatch):
    y = np.random.default_rng(0).normal(size=60)
    seen = []

    def fake(X, y, cat, ntr, nva, task, k, seed, p):
        seen.append((p, ntr))
        off = abs(np.log(p["learning_rate"] / 0.02)) + (0.0 if ntr == 30 else 5.0)
        return (y[ntr:] + off).reshape(-1, 1), 100

    monkeypatch.setitem(bench.RIVALS, "catboost", fake)
    X, space = np.zeros((60, 1)), {"learning_rate": ["log", 0.005, 0.1], "depth": ["int", 4, 8], "grow_policy": ["SymmetricTree", "Depthwise"], "x": 1}
    p = dict(key="a/0", first=[{}, {"learning_rate": 0.08}], space=space, n=20, rounds=10000)
    bench._FITS.clear()
    raw, it, extra = bench.fit_search(X, y, None, 30, 10, "regression", 1, 0, {**p, "then": ""})
    rates = [q["learning_rate"] for q, _ in seen]
    assert len(seen) == 20 and rates[:2] == [0.05, 0.08] and min(rates[2:]) >= 0.005 and max(rates[2:]) <= 0.1
    assert all(q["iterations"] == 10000 and q["od_wait"] == round(5 / q["learning_rate"]) for q, _ in seen)
    b = int(np.argmin(np.abs(np.log(np.array(rates) / 0.02))))
    assert extra["trial"] == b and raw[0, 0] - y[30] == pytest.approx(abs(np.log(rates[b] / 0.02)))
    # Later arms of the cell use the stored trials; only the new fit is run, at half the rate and with twice the limit.
    bench.fit_search(X, y, None, 30, 10, "regression", 1, 0, {**p, "then": "half"})
    assert len(seen) == 21 and seen[-1][0]["learning_rate"] == rates[b] / 2 and seen[-1][0]["iterations"] == 20000
    _, it, extra = bench.fit_search(X, y, None, 30, 10, "regression", 1, 0, {**p, "then": "half refit"})
    assert len(seen) == 22 and seen[-1][1] == 40 and seen[-1][0]["iterations"] == 120 == extra["asked"] and seen[-1][0]["learning_rate"] == rates[b] / 2
    top = bench.fit_search(X, y, None, 30, 10, "regression", 1, 0, {**p, "then": "top5"})[0]
    assert len(seen) == 22 and top[0, 0] - y[30] == pytest.approx(np.sort(np.abs(np.log(np.array(rates) / 0.02)))[:5].mean())
    bench._FITS.clear()
    bench.fit_search(X, y, None, 30, 10, "regression", 1, 0, {**p, "key": "a/1", "then": ""})
    assert [q["learning_rate"] for q, _ in seen[22:24]] == [0.05, 0.08] and seen[24][0]["learning_rate"] != rates[2]


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_search_treats_lightgbm_like_catboost(monkeypatch, task):
    """z1: 20 LightGBM settings, the best again at half its rate and on all labelled rows, with lines in the leaves where asked."""
    import arms_z1
    import lightgbm as lgb

    r = np.random.default_rng(0)
    X, k = r.normal(size=(500, 4)), 3 if task == "multiclass" else 1
    X[:, 3], cat = r.integers(0, 3, 500), np.array([False] * 3 + [True])
    y = X[:, 0] * 2 + X[:, 1] + 0.1 * r.normal(size=500)
    y = y if task == "regression" else np.digitize(y, [-1, 1] if k == 3 else [0]).astype(float)
    calls, train = [], lgb.train

    def spy(par, tr, rounds, **kw):
        m = train(par, tr, min(rounds, 40), **kw)
        calls.append((par, rounds, m.model_to_string().count("is_linear=1")))
        return m

    monkeypatch.setattr(lgb, "train", spy)
    bench._FITS.clear()
    arms = {a: (f, {**p, "key": "t/0", "n": 4} if f == "search" else p) for a, f, p in arms_z1.ARMS}
    for name, lines in (("G_lin", True), ("G_plain", False)):
        calls.clear()
        for then, new in (("", 4), ("_half_refit", 2)):
            family, p = arms[name + then]
            raw, it, *_ = bench.fit_search(X, y, cat, 300, 100, task, k, 0, p)
            assert raw.shape == (200, k) and np.isfinite(raw).all() and len(calls) == new + (4 if then else 0)
        rate = [par["learning_rate"] for par, _, _ in calls]
        assert rate[0] == 0.05 and all(n == 10000 for _, n, _ in calls[:4]) and calls[4][1] == 20000 and rate[4] == rate[5] in [v / 2 for v in rate[:4]]
        assert all((c > 0) == lines for _, _, c in calls)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_arms_of_the_final_comparison_run(tmp_path, monkeypatch, task):
    import arms_final

    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 4))
    X[:, 3] = rng.integers(0, 4, 400)
    s = X[:, 0] + X[:, 1] * X[:, 2] + (X[:, 3] == 1)
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-0.5, 0.7]).astype(float)}[task]
    np.savez(tmp_path / "toy.npz", X=X, y=y, cat=np.array([0, 0, 0, 1], bool))
    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "ROUNDS", 25)
    monkeypatch.setattr(bench, "_DLL", lab.build(tmp_path / "build"))
    small = json.loads(json.dumps(arms_final.ARMS), object_hook=lambda o: {**o, **{a: b for a, b in dict(rounds=25, n=4).items() if a in o}})
    rows = bench.cell(("toy", task, 0, small))
    assert [r["arm"] for r in rows] == [a for a, *_ in arms_final.ARMS] and not any(r.get("error") for r in rows)
    r = {x["arm"]: x for x in rows}
    assert len({x["guess"] for x in rows}) == 1 and rows[0]["guess"] > 0
    assert r["C_best"]["trial"] == r["C_half_refit"]["trial"] and r["C_best"]["test"] != r["C_half_refit"]["test"] and r["E_slow_refit"]["valid"] == r["E_slow"]["valid"]


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_arms_of_the_library_acceptance_run(tmp_path, monkeypatch, task):
    import arms_w1

    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 4))
    X[:, 3] = rng.integers(0, 4, 400)
    s = 2 * X[:, 0] + X[:, 1] * X[:, 2] + (X[:, 3] == 1)
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-0.5, 0.7]).astype(float)}[task]
    np.savez(tmp_path / "toy.npz", X=X, y=y, cat=np.array([0, 0, 0, 1], bool))
    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "ROUNDS", 25)
    monkeypatch.setattr(bench, "_DLL", lab.build(tmp_path / "build"))
    rows = bench.cell(("toy", task, 0, json.loads(json.dumps(arms_w1.ARMS))))
    assert [r["arm"] for r in rows] == [a for a, *_ in arms_w1.ARMS] and not [r["error"] for r in rows if r.get("error")]
    r = {x["arm"]: x["test"] for x in rows}
    assert r["N_nopairs"] != r["N_full"] != r["N_nosets"] and (r["N_nolines"] == r["N_full"]) == (task == "multiclass")


def test_choose_takes_the_best_member_on_validation_and_refits_its_partner(monkeypatch):
    y, seen = np.arange(60.0), []

    def fake(X, y, cat, ntr, nva, task, k, seed, p):
        seen.append((p["name"], ntr, p.get("rounds")))
        off = np.full(len(y) - ntr, p["test"])  # the test rows say the opposite of the validation rows
        off[:nva] = p["valid"]
        return (y[ntr:] + off).reshape(-1, 1), 100

    monkeypatch.setitem(bench.RIVALS, "fake", fake)
    member = lambda name, valid, test: ["fake", dict(name=name, valid=valid, test=test)]  # noqa: E731
    p = dict(members=[member("a", 2.0, 0.0), member("b", 1.0, 3.0), member("c", 3.0, 0.0)], then=[member(n, 9.0, 4.0) for n in ("A", "B", "C")], stretch=1.2)
    bench._FITS.clear()
    raw, it, extra = bench.fit_choose(np.zeros((60, 1)), y, None, 30, 10, "regression", 1, 0, p)
    assert extra["trial"] == 1 and [s[0] for s in seen] == ["a", "b", "c", "B", "B"]
    assert seen[-1] == ("B", 40, 120) and raw.shape == (30, 1) and raw[-1, 0] - y[-1] == 4.0
    bench.fit_choose(np.zeros((60, 1)), y, None, 30, 10, "regression", 1, 0, {**p, "members": p["members"][:1], "then": p["then"][:1]})
    assert [s[0] for s in seen[5:]] == ["A", "A"]  # members fitted before are not fitted again


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_arms_of_our_own_search_run(tmp_path, monkeypatch, task):
    import arms_pk1

    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    X[:, 3], X[:, 4] = rng.integers(0, 4, 400), rng.integers(0, 2, 400)
    s = X[:, 0] + X[:, 1] * X[:, 2] + (X[:, 3] == 1) + X[:, 4]
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-0.5, 0.7]).astype(float)}[task]
    np.savez(tmp_path / "toy.npz", X=X, y=y, cat=np.array([0, 0, 0, 1, 1], bool))
    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "ROUNDS", 25)
    monkeypatch.setattr(bench, "_DLL", lab.build(tmp_path / "build"))
    small = json.loads(json.dumps(arms_pk1.ARMS), object_hook=lambda o: {**o, **({"rounds": 25} if "rounds" in o else {})})
    rows = bench.cell(("toy", task, 0, small))
    assert [r["arm"] for r in rows] == [a for a, *_ in arms_pk1.ARMS] and not [r["error"] for r in rows if r.get("error")]
    r = {x["arm"]: x for x in rows}
    singles = [r[f"P_{n}"] for n in arms_pk1.ORDER]
    assert len({x["test"] for x in singles}) >= 6  # the shapes are different models
    for n in (4, 8):
        assert r[f"P{n}_slow_refit"]["trial"] == int(np.argmin([x["valid"] for x in singles[:n]]))
        assert (r[f"P{n}_slow_refit"]["test"] == r["E_slow_refit"]["test"]) == (r[f"P{n}_slow_refit"]["trial"] == 0)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_level_of_linear_leaves_is_shrunken_for_the_log_loss_only(tmp_path, monkeypatch, task):
    import arms_x1

    rng = np.random.default_rng(2)
    X = rng.normal(size=(900, 4))
    s = 3 * X[:, 0] + X[:, 1]
    y = {"regression": s, "binary": (s > 0).astype(float), "multiclass": np.digitize(s, [-2, 2]).astype(float)}[task]
    np.savez(tmp_path / "toy.npz", X=X, y=y, cat=np.zeros(4, bool))
    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "ROUNDS", 60)
    rows = bench.cell(("toy", task, 0, json.loads(json.dumps(arms_x1.ARMS))))
    assert [r["arm"] for r in rows] == [a for a, *_ in arms_x1.ARMS] and not [r["error"] for r in rows if r.get("error")]
    r = {x["arm"]: x["test"] for x in rows}
    assert (r["shipped"] == r["shipped_level"]) == (task == "regression")

    from repleafgbm.core.leaf_models import EmbeddedLinearLeafModel

    assert EmbeddedLinearLeafModel.small_hessians is False
