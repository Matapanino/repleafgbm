"""A job that kills its worker is reported after three tries and takes no other job with it."""
import json
import os
import time

import bench


def fake_cell(job):
    _, name, seed, arm, _, _ = job
    if arm == "killer" and name == "a":
        time.sleep(0.2)
        os._exit(1)
    time.sleep(0.3)
    return dict(dataset=name, seed=seed, arm=arm, folds=[{}], test=0.1, valid=0.0)


def test_a_dying_worker_costs_only_its_own_job(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "cell", fake_cell)
    arms = [("one", "x", {}), ("killer", "x", {}), ("two", "x", {}), ("three", "x", {})]
    bench.run_all("nowhere", [("a", 0), ("b", 0), ("c", 0)], arms, 60, workers=3, work=tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [(r["dataset"], r["arm"]) for r in rows if "error" in r] == [("a", "killer")]
    assert sorted((r["dataset"], r["arm"]) for r in rows) == sorted((t, a[0]) for t in "abc" for a in arms)
    assert json.loads((tmp_path / "results.summary.json").read_text())["errors"] == 1
