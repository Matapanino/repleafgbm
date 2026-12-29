"""Protocol checks on synthetic rows only."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import adapter
import push
import pytest


def package(monkeypatch, module, wave, wheel=None):
    """Capture the actual script and plan in memory, with portable paths."""
    files = {}
    root = Path("/output")
    stat = Path.stat
    with monkeypatch.context() as m:
        m.setattr(Path, "mkdir", lambda *a, **kw: None)
        m.setattr(Path, "write_text", lambda p, s: files.update({p.name: s.encode()}))
        m.setattr(Path, "write_bytes", lambda p, s: files.update({p.name: s}))
        read = Path.read_bytes
        m.setattr(Path, "read_bytes", lambda p: files[p.name] if root in p.parents else read(p))
        m.setattr(Path, "stat", lambda p, **kw: SimpleNamespace(st_size=len(files[p.name])) if p.name == "run.py" else stat(p, **kw))
        m.setattr(sys, "executable", "/python")
        m.setattr(sys, "argv", ["push.py", "--arms", module, "--wave", wave, "--out", str(root),
                               "--manifest", str(push.HERE / "time_tables.json"), "--shards", "1", "--seeds", "0",
                               *(["--wheel", str(wheel)] if wheel else [])])
        push.main()
    plan = f"plan-repleaf-strong-{wave}-s0.json"
    files[plan] = files[plan].replace(str(push.HERE).encode(), b"/strong")
    return files


def test_legacy_bytes(monkeypatch):
    files = package(monkeypatch, "arms_final2_lib", "old")
    # Golden bytes of an ordinary kernel, including the exact generated source. Before df1 only RAYON_NUM_THREADS was missing from it.
    assert {k: push.sha(v) for k, v in files.items()} == {
        "run.py": "d98b8a9283d1468cf9bdbd79a8b6abbc171936267159b1df19dbea0c494fdd58",
        "config.json": "0a61152b8476a21ede53ef6053fac36c21ee52724a6d21f8f04f45204b7b3512",
        "kernel-metadata.json": "bbcf582747cd1a62cb16d0c933e4f0504886b81956981e914347035f9d2b29d6",
        "plan-repleaf-strong-old-s0.json": "239b84ccedb724b70bd8efac06a73d41635f42f6e7fffe079b0c7828cc975c10",
    }


TABLES = [["a", "binary"], ["b", "regression"]]


def records():
    import time_bench as t

    for name, task in TABLES:
        for threads in (1, 4):
            for pos, (arm, repeat) in enumerate(t.order(name, threads), 1):
                sec = (2 if name == "a" else 8) if arm == "R_best" else 1
                yield dict(dataset=name, task=task, seed=0, arm=arm, repeat=repeat, position=pos,
                           threads=threads, sec=sec, cpu_sec=1, peak_bytes=1024, rounds=3, test=1, valid=1, rayon=None)
        fn = dict(file="tree.py", line=1, name="grow", own=1, cumulative=2)
        yield dict(dataset=name, task=task, seed=0, arm="R_best", threads=1, repeat=0, position=14,
                   profile=[dict(fn, line=i) for i in range(25)], groups={"split search": 25})


def test_order():
    import time_bench as t

    draws = []
    for ds in json.loads((push.HERE / "time_tables.json").read_text()):
        for threads in (1, 4):
            seq = t.order(ds["name"], threads)
            assert seq == t.order(ds["name"], threads)
            names = [a for a, _ in seq]
            assert len(seq) == 13 and len(set(names)) == 7
            assert all(a != b for a, b in zip(names, names[1:]))
            for a in set(names):
                assert [i for b, i in seq if a == b] == ([1] if a == "C_best20" else [1, 2])
            draws.append(tuple(seq))
    assert len(set(draws)) == len(draws)


@pytest.mark.parametrize("threads", [1, 4])
def test_threads(monkeypatch, threads):
    import time_bench as t

    env = t.environment(threads)
    for key in ("OMP", "OPENBLAS", "MKL", "REPLEAFGBM", "RAYON"):
        assert env[key + "_NUM_THREADS"] == str(threads)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    src = t.threaded_bench((push.HERE / "bench.py").read_text())
    ns = {}
    exec(src, ns)
    import os
    assert all(os.environ[k] == v for k, v in env.items())
    # Check the actual arguments to the trainers and data constructors.
    import numpy as np

    calls = []
    def capture(*args, **kw):
        calls.append(kw)
        return SimpleNamespace(best_iteration=1, predict=predict, fit=lambda *a, **k: None, get_best_iteration=lambda: 0)

    def predict(*args, **kw):
        calls.append(kw)
        return np.zeros(8)

    def train(params, *a, **kw):
        return capture(**params)

    monkeypatch.setitem(sys.modules, "catboost", SimpleNamespace(CatBoost=train, Pool=capture))
    monkeypatch.setitem(sys.modules, "lightgbm", SimpleNamespace(Dataset=capture, train=train, early_stopping=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "xgboost", SimpleNamespace(DMatrix=capture, train=train))
    for family, arg, count in [("catboost", "thread_count", 5), ("lightgbm", "num_threads", 2), ("xgboost", "nthread", 4)]:
        calls.clear()
        ns["RIVALS"][family](np.ones((20, 1)), np.ones(20), np.array([False]), 12, 4, "binary", 1, 0, {})
        assert [k[arg] for k in calls if arg in k] == [threads] * count


def test_ratios_and_noise(capsys):
    import verdict_tm1 as v

    rows = list(records())
    second = [r for r in rows if r["repeat"] == 2]
    for r in second:
        r["sec"] *= 1.2
    v.report(rows, TABLES)
    output = capsys.readouterr().out
    assert output.count("R_best / C_best20 4.400") == 2  # the mean of two runs against the single search
    assert output.count("R_best / C_default 4.000") == 2
    for r in second[:6]:
        r["sec"] *= 2
    v.report(rows, TABLES)
    assert capsys.readouterr().out
    assert "split search" in output
    second[6]["sec"] *= 2
    with pytest.raises(ValueError, match="quiet"):
        v.report(rows, TABLES)
    assert not capsys.readouterr().out


def test_thread_leak():
    import verdict_tm1 as v

    rows = list(records())
    next(r for r in rows if r["repeat"] and r["threads"] == 1)["cpu_sec"] = 30
    with pytest.raises(ValueError, match="threads"):
        v.report(rows, TABLES)


@pytest.mark.parametrize("change", [dict(error="bad"), dict(test=float("nan")), dict(sec=0), dict(position=99),
                                    dict(threads=2), dict(seed=1), dict(rayon=4), dict(repeat=0)])
def test_refuse(change):
    import verdict_tm1 as v

    rows = list(records())
    for bad in (rows[:-1], rows[1:], rows + rows[:1], [rows[0] | change, *rows[1:]]):
        with pytest.raises(ValueError):
            v.report(bad, TABLES)


def test_timing_plan_and_resume(monkeypatch):
    import time_bench as t

    monkeypatch.setattr(push, "library_zip", lambda wheel: b"wheel")
    files = package(monkeypatch, "time_bench", "tm1", "repleafgbm_native-0.5.0-cp313.whl")
    cfg = json.loads(files["config.json"])
    task = json.loads(files["plan-repleaf-strong-tm1-s0.json"])["tasks"][0]
    assert task["expected_units"] == list(dict(t.schedule(cfg["datasets"])))
    assert len(task["expected_units"]) == 24 and cfg["seeds"] == [0]
    assert cfg["arms"][4][2]["n"] == 20 and cfg["arms"][4][2]["then"] == "half refit"
    assert cfg["arms"][2][2]["member"][1]["learning_rate"] == 0.025
    assert b"time_bench.run" in files["run.py"] and b"lab.build" not in files["run.py"]
    rows = list(records())
    cfg["datasets"] = TABLES
    task.update(kernel_dir=".", expected_units=list(dict(t.schedule(TABLES))), config_sha256=push.config_sha(cfg))
    req = dict(task=task, attempt=dict(source_sha256="s"), output_dir=".")
    files["config.json"] = json.dumps(cfg).encode()
    files["identity.json"] = json.dumps(dict(config_sha256=push.config_sha(cfg))).encode()
    monkeypatch.setattr(Path, "read_bytes", lambda p: files[p.name])
    monkeypatch.setattr(Path, "read_text", lambda p: files[p.name].decode())
    for data, status in [(rows, "complete"), (rows[:-1], "incomplete"), (rows[1:], "incomplete")]:
        files["results.jsonl"] = "\n".join(map(json.dumps, data)).encode()
        result = adapter.validate(req)
        assert result["status"] == status
        assert len(result["completed_units"]) == (4 if status == "complete" else 3)


def test_budget_and_partial_resume(monkeypatch):
    import io

    import time_bench as t

    rows = list(records())
    original = {(r["dataset"], r["threads"], r["position"]): r for r in rows}
    calls = []
    files = {"results.jsonl": "\n".join(map(json.dumps, rows[:3]))}

    class Append(io.StringIO):
        def __init__(self, s):
            super().__init__(s)
            self.seek(0, 2)

        def flush(self):
            files["results.jsonl"] = self.getvalue()

    def launch(job, recipe, timeout):
        assert len(files["results.jsonl"].splitlines()) == len(calls)
        key = job["dataset"], job["threads"], job["position"]
        calls.append(key)
        return original[key]

    monkeypatch.setattr(t, "launch", launch)
    monkeypatch.setattr(t, "time", SimpleNamespace(monotonic=lambda: len(calls)))
    monkeypatch.setattr(Path, "exists", lambda p: p.name in files)
    monkeypatch.setattr(Path, "read_text", lambda p: files[p.name])
    monkeypatch.setattr(Path, "write_text", lambda p, s: files.update({p.name: s}))
    monkeypatch.setattr(Path, "open", lambda p, mode: Append(files[p.name]))

    cfg = dict(datasets=TABLES, arms=t.arms(), budget=1)
    t.run(cfg)
    assert calls == [("a", 1, i) for i in range(1, 15)]
    assert json.loads(files["results.summary.json"])["done"] == 1
    t.run(cfg | dict(budget=100))
    assert len(calls) == len(rows)
    assert json.loads(files["results.summary.json"])["complete"]
    assert len(t.checked(map(json.loads, files["results.jsonl"].splitlines()), TABLES)[0]) == 4


def test_incomplete_profile():
    import verdict_tm1 as v

    rows = list(records())
    rows[-1]["profile"][0].pop("name")
    with pytest.raises(ValueError):
        v.report(rows, TABLES)
