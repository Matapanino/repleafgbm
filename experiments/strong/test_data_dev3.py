"""Offline checks for the third table freeze."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data_dev3 as d


def read(name):
    return json.loads(Path(__file__).with_name(name).read_text())


def test_plan():
    plan = read("dev3_plan.json")
    earlier = read("splits.json") + read("dev2.json")
    dev = [r for r in plan if r["role"] == "dev"]
    assert len(plan) == 124
    assert Counter(r["task"] for r in dev) == dict(binary=40, regression=40, multiclass=20)
    counts = {"bin": (11, 7, 6, 16), "mul": (3, 6, 6, 5), "reg": (5, 13, 12, 10)}
    cells = {task + "-" + band: n for task, sizes in counts.items()
             for band, n in zip("ABCD", sizes)}
    assert Counter(r["cell"] for r in dev) == cells
    assert Counter(r["cell"] for r in plan if r["role"] == "reserve") == dict.fromkeys(cells, 2)
    # Promotional releases and the mixed Criteo target.
    assert not {47345, 47370, 47372, 48611, 47039} & {r["id"] for r in plan}
    assert len(d.PREVIOUS) == 91 + 52
    for key in ("id", "name", "origin"):
        assert len({r[key] for r in plan}) == len(plan)
    assert not {r["id"] for r in earlier} & {r["id"] for r in plan}
    # Known aliases of earlier sources, including the earlier 'credit' task.
    assert not {46929, 46914, 40981, 46963, 41440, 45072} & {r["id"] for r in plan}
    def normal(name):
        return re.sub("[^a-z0-9]", "", name.lower())
    old = set(map(normal, d.PREVIOUS))
    for r in plan:
        assert re.fullmatch(r"[A-Za-z0-9_]+", r["name"])
        assert all(normal(r[k]) not in old for k in ("name", "openml_name", "origin"))
        assert r["target"] and r["description"] and r["suite"]
        assert r["target"] not in r.get("keep", [])
        defaults = (r["openml_target"] or "").split(",")
        for other in set(defaults) - {"", r["target"]}:
            assert other in r.get("drop", []) or ("keep" in r and other not in r["keep"])
        assert r["rows"] >= 667 and 0 <= r["categorical_columns"] <= r["columns"]
        band = sum(r["rows"] >= n for n in (1500, 5000, 15000))
        assert r["cell"] == r["task"][:3] + "-" + "ABCD"[band]
        assert r["stratum"] == d.stratum(r["columns"], r["categorical_columns"], r["max_levels"])
        assert r["columns"] >= 4
    assert d.quotas(plan) == dict(dev=100, cat_major=37, cat_major_high=16,
                                  shortfall=dict(dev=0, cat_major=0, cat_major_high=0))


def test_boundaries():
    assert d.stratum(4, 2, 251) == "other"
    assert d.stratum(5, 3, 250) == "cat_major"
    assert d.stratum(5, 3, 251) == "cat_major_high"


def spec(i, role="dev"):
    return dict(id=i, name=f"t{i}", task="regression", role=role, cell="reg-A",
                target="out", rows=700, stratum="cat_major_high", drop=["later"])


def frame(i):
    rng = np.random.default_rng(i)
    x, z, u, v, y = rng.normal(size=(5, 700))
    return pd.DataFrame(dict(x=x, z=z, u=u, v=v, out=y, later=y))


def test_single_file_and_freeze(tmp_path, capsys):
    # Exercise the generated kernel without the repository or the network.
    ns = {"__name__": "offline"}
    exec(d.bundle(), ns)
    assert ns["PLAN"] == read("dev3_plan.json")
    assert ns["PREVIOUS"] == d.PREVIOUS
    old = tmp_path / "inputs"
    for i, group in enumerate(["first", "second"], 1):
        (old / group).mkdir(parents=True)
        x = frame(i)
        np.savez(old / group / f"{group}.npz", X=x[["x", "z"]].values,
                 y=x.out.values, cat=np.zeros(2, bool))
    work = tmp_path / "out"
    plan = [spec(i) for i in range(1, 5)] + [spec(i, "reserve") for i in range(5, 10)]
    plan[4]["cell"] = "reg-B"
    def fake(i):
        if i == 6:
            raise OSError("unavailable")
        x = frame(3 if i == 4 else i)
        if i == 3:
            for k in "abcde":
                x[k] = (np.arange(700) % 251).astype(str)
        return x
    ns["fetch"] = fake
    ns["main"](work, old, plan, ["first", "second"])
    rows = json.loads((work / "dev3.json").read_text())
    assert [r["id"] for r in rows if r["role"] == "dev"] == [3, 7, 8, 9]
    assert rows[0]["why"] == "shares rows with first"
    assert rows[1]["why"] == "shares rows with second"
    assert rows[3]["why"] == "shares rows with t3"
    assert rows[4]["role"] == "reserve" and rows[5]["why"] == "error"
    assert len(json.loads((work / "manifest.json").read_text())) == len(plan)
    assert len([o for o in json.loads((work / "overlap.json").read_text()) if o["same"]]) == 3
    with np.load(work / "data/t3.npz") as z:
        assert z["X"].shape == (700, 9)
        assert z["cat"].sum() == 5
        np.testing.assert_array_equal(z["y"], frame(3).out)
    report = d.quotas(rows)
    assert report["shortfall"] == dict(dev=96, cat_major=29, cat_major_high=9)
    assert json.dumps(report) in capsys.readouterr().out
    with pytest.raises(ValueError, match="second"):
        ns["main"](work, old / "first", plan, ["first", "second"])


def test_first_reserve_and_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "fetch", frame)
    plan = [dict(spec(1), drop=[]), spec(2, "reserve"), spec(3, "reserve")]
    rows, gaps = d.main(tmp_path, tmp_path / "empty", plan, [])
    assert "target" in rows[0]["error"]
    assert [r["role"] for r in rows] == ["skipped", "dev", "reserve"]
    assert gaps == {}
    rows, gaps = d.main(tmp_path, tmp_path / "empty", plan[:1], [])
    assert gaps == {"reg-A": 1}
    assert d.quotas(rows)["shortfall"]["cat_major_high"] == 10


def test_exclusions_and_explicit_missing_values(tmp_path, monkeypatch):
    by_id = {r["id"]: r for r in d.PLAN}
    assert "price_per_sqft" in by_id[43814]["drop"]
    assert "size_in_sqft" not in by_id[43814]["drop"]
    assert {"url_hash", "query_id"} <= set(by_id[42733]["drop"])
    assert "IBS_POST" in by_id[45648]["drop"]
    assert "price" in by_id[46660]["drop"]
    assert "motor_UPDRS" in by_id[4531]["drop"]
    assert {"Treatment", "Behavior", "Genotype", "MouseID"} <= set(by_id[40966]["drop"])
    x = frame(1)
    x.loc[:19, "out"] = -9
    x["category"] = (np.arange(len(x)) % 350).astype(str)
    monkeypatch.setattr(d, "fetch", lambda _: x)
    r = d.freeze(dict(spec(1), missing_value=-9, keep=["category", "x", "z", "u", "v"]), tmp_path)
    assert r["n"] == 680 and r["d"] == 4
    assert r["max_levels"] == 0 and r["stratum"] == "other"


def test_width_and_variance_limits(tmp_path, monkeypatch):
    def fake(i):
        x = frame(i)
        if i == 1:
            x["v"] = 1  # prepare drops the fourth predictor
        if i in (2, 3):
            # Seven hundred rows would give an odd tail, so use 800.
            x = x.reindex(range(800), fill_value=0.0)
            scale = 3 if i == 3 else 3.00001
            y = np.zeros(800)
            y[:8] = [scale, -scale] * 4
            y[8:56] = [1, -1] * 24  # 72 / (72 + 48) at the limit
            x["out"] = np.random.default_rng(i).permutation(y)
        return x

    plan = [spec(1), dict(spec(2), rows=800), dict(spec(3, "reserve"), rows=800),
            spec(4, "reserve")]
    monkeypatch.setattr(d, "fetch", fake)
    rows, gaps = d.main(tmp_path, tmp_path / "empty", plan, [])
    assert "predictors" in rows[0]["error"]
    assert "top1" in rows[1]["error"]  # rejects even if rounded to 0.6000
    assert [r["role"] for r in rows] == ["skipped", "skipped", "dev", "dev"]
    assert rows[2]["d"] == 4 and rows[2]["top1"] == 0.6
    assert gaps == {}
