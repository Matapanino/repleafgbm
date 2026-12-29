"""The frozen comparison on synthetic rows and invented results only."""
import json
import sys

import bench
import models as M
import numpy as np
import pack
import pandas as pd
import pytest
from smoke import table


@pytest.mark.parametrize("time_varying", [False, True])
def test_library_fits_all_known_rows_and_uses_its_own_curves(monkeypatch, time_varying):
    X, cat, y = table(2, 240)
    p = dict(n_folds=4, time_varying=time_varying)
    y0 = y / np.median(abs(y[:120]))
    F = M.frame(X, cat)
    m = M.RepLeafSurvival(n_estimators=2000, early_stopping_rounds=50, random_state=7, **p)
    m.fit(F.iloc[:160], y0[:160])
    at = M.S.horizons(y0[:120])
    want = m.predict_survival_function(F.iloc[160:], at)
    for labels in (y0, np.r_[y0[:160], -y0[160:]]):
        raw, info = M.fit_library(p, X, cat, labels, 120, 40, 7)
        np.testing.assert_array_equal(raw, m.predict(F))
        np.testing.assert_array_equal(info["curves"](slice(160, None), at), want)
    monkeypatch.setattr(M.S, "recalibrate", lambda *a: pytest.fail("unexpected repair"))
    out = M.run("library", p, X, cat, y, 120, 40, 7)
    assert out["ibs"] == out["ibs_own"] == M.S.brier(y0[:120], y0[160:], want, at)


def test_cat_cox_maximizes_validation_likelihood_and_xgb_accepts_depth():
    args = (*table(0, 240), 120, 40, 1)
    grid = [dict(depth=d) for d in (2, 6)]
    fits = [M.fit_catboost(q, *args) for q in grid]
    best = np.argmin([M.cox_deviance(args[2][120:160], raw[120:160]) for raw, _ in fits])
    _, info = M.fit_pick(dict(family="catboost", among=grid, maximize=True), *args)
    assert info["picked"] == best
    M.fit_xgboost(dict(objective="survival:cox", max_depth=2), *args)


def test_all_arms_run(tmp_path):
    from arms_final import ARMS

    units = [("a", 0), ("b", 1)]
    for name, seed in units:
        X, cat, y = table(seed, 210)
        np.savez(tmp_path / f"{name}.npz", X=X, cat=np.array(cat, bool), y=y)
    bench.run_all(tmp_path, units, ARMS, 120, work=tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 22
    for r in rows:
        for f in r["folds"]:
            assert "failed" not in f, (r["arm"], f.get("failed"))
            assert np.isfinite([f["ibs"], f["c"], f["nll"]]).all()
            if r["arm"] in ("cat_folds", "xgb_folds"):
                assert all(0 <= f[f"picked_{i}"] < 8 for i in range(4))
            if r["arm"] in ("lib_time", "lib_folds"):
                assert f["ibs"] == f["ibs_own"]


def test_pack_role_and_source(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([dict(name=role, role=role, sha="abc", n=400, d=5, events=100)
                                for role in ("holdout", "dev")]))
    monkeypatch.setattr(pack, "library_zip", lambda _: b"test")
    opts = ["--role", "holdout", "--data", "owner/kept"]
    for role, data, flags in [("dev", pack.DATA, []), ("holdout", "owner/kept", opts)]:
        monkeypatch.setattr(sys, "argv", ["pack", "--wave", "svf", "--arms", "arms_final",
                                          "--manifest", str(path), "--wheel", "-",
                                          "--out", str(tmp_path), *flags])
        pack.main()
        folder = tmp_path / "repleaf-survival-svf"
        cfg = json.loads((folder / "config.json").read_text())
        assert cfg["units"] == [[role, i] for i in range(10)] and cfg["data"] == data
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        plan = json.loads((tmp_path / "plan-repleaf-strong-svf.json").read_text())
        assert meta["dataset_sources"] == [data]
        assert plan["tasks"][0]["input_hashes"] == {role: "abc"}


def effects(nonzero=10, **changes):
    import verdict_final as V

    rows = []
    for arm, *_ in V.ARMS:
        i, c = changes.get(arm, (0, 0))
        for k, name in enumerate(V.TABLES, 1):
            k = k if k <= nonzero else 0
            rows.append(dict(table=name, arm=arm, ibs=0.15 * np.exp(i * k / 100),
                             c=0.7 + c * k / 100, nll=1, uno=0.7, ibs_km=0.2))
    return V.read(pd.DataFrame(rows))


def test_signs_holm_and_rules():
    import verdict_final as V

    tied = effects()
    assert [s[0] for s in V.decide(tied)] == ["3", "6", "7"]
    assert not tied.beats.any() and not tied.worse.any()
    win = (1, -1)
    t = effects(**dict.fromkeys(V.RIVALS, win), lib_one=win, ridge_all=win, xgb_folds=win)
    a = t.loc["cat_tuned"]
    assert a.dI == pytest.approx(-5.5) and a.dC == pytest.approx(5.5)
    assert a.better == a.betterC == 10 and a.pI == a.pC == 1 / 1024
    assert a.holmI == a.holmC == 5 / 1024
    assert [s[0] for s in V.decide(t)] == ["1", "4", "5", "7"]
    assert "cat_folds" in V.decide(t)[1] and "xgb_folds" not in V.decide(t)[1]
    t = effects(xgb_tuned=(-1, 0), sk_boost=(0, 1), cat_tuned=(1, 1), lib_time=win)
    assert not t.loc["cat_tuned", ["beats", "worse"]].any()
    line = V.decide(t)[0]
    assert "xgb_tuned" in line and "sk_boost" in line and line.startswith("2")
    t = effects(sk_forest=(0, -1), cat_tuned=(1, 0), cat_folds=win)
    assert "sk_forest" in V.decide(t)[0] and [s[0] for s in V.decide(t)] == ["3", "6", "7"]
    adjusted = V.holm(pd.Series([0.5, 0.004, 0.006, 0.005, 1]))
    np.testing.assert_allclose(adjusted, [1, 0.02, 0.02, 0.02, 1])


def test_holm_changes_only_rival_wins():
    t = effects(7, cat_tuned=(1, 0), xgb_tuned=(0, 1), lib_one=(1, 0))
    assert t.pI.cat_tuned < 0.025 < t.holmI.cat_tuned
    assert not t.beats.cat_tuned and t.worse.xgb_tuned and t.beats.lib_one


def test_complete_run_or_no_verdict(tmp_path, capsys):
    import verdict_final as V

    f = dict(ibs=0.15, c=0.6, nll=1, uno=0.6, ibs_km=0.2, picked=0,
             **{f"picked_{i}": i for i in range(4)})
    rows = [dict(dataset=t, seed=s, arm=a, events=300, n=500, sec=6,
                 folds=[f.copy() for _ in range(3)])
            for t in V.TABLES for s in range(10) for a, *_ in V.ARMS]
    path = tmp_path / "results.jsonl"

    def run(records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        V.main([path])

    for bad in (rows[:-1], rows + rows[:1], rows[110:], rows[11:],
                [dict(rows[0], dataset="other"), *rows[1:]], [dict(rows[0], folds=[f]), *rows[1:]],
                [dict(rows[0], seed=10), *rows[1:]], [dict(rows[0], error="bad"), *rows[1:]]):
        with pytest.raises(ValueError):
            run(bad)
    for change in (dict(ibs=np.nan), dict(c=1.2), dict(picked=8)):
        with pytest.raises(ValueError):
            bad = dict(f, **change)
            run([dict(r, folds=[bad] * 3) if r["arm"] == "cat_tuned" else r for r in rows])
    capsys.readouterr()
    fits = [fold for r in rows if r["arm"].startswith("lib_") for fold in r["folds"]]
    for fold in fits[:9]:
        fold["failed"] = "failed"
    run(rows)
    assert "no clear difference" in capsys.readouterr().out
    fits[9]["failed"] = "failed"
    del fits[-1]["ibs"]  # the failure gate precedes even reading the scores
    with pytest.raises(SystemExit):
        run(rows)
    out = capsys.readouterr().out
    assert "10/900" in out and "dI" not in out and "picked" not in out
