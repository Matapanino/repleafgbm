"""The adapter must accept only finished units and must stop on arm errors."""
import json
from pathlib import Path

import adapter
import push


def case(tmp_path, lines, units, **more):
    cfg = dict(datasets=[["a", "regression"]], seeds=[0, 1], arms=[["x", "lab", {}], ["y", "lab", {}]], budget=1, **more)
    folder = push.write_kernel(tmp_path / "k0", "k0", cfg)
    out = tmp_path / "out"
    out.mkdir()
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    (out / "identity.json").write_text(json.dumps(dict(config_sha256=push.config_sha(cfg))))
    task = dict(kernel_dir=str(folder), expected_units=units, protocol_sha256="p", config_sha256=push.config_sha(cfg),
                input_hashes={"a": "h"})
    attempt = dict(source_sha256="s", slug="u/k0")
    return dict(task=task, attempt=attempt, output_dir=str(out))


def rec(seed, arm, **kw):
    return dict(dataset="a", seed=seed, arm=arm, valid=1.0, test=1.0, **kw)


def test_a_restart_reads_the_same_tables(tmp_path):
    req = case(tmp_path, [rec(0, "x"), rec(0, "y")], ["a|0", "a|1"], data="u/other-tables")
    sources = lambda folder: json.loads((Path(folder) / "kernel-metadata.json").read_text())["kernel_sources"]
    assert sources(req["task"]["kernel_dir"]) == ["u/other-tables"]
    r = adapter.prepare_resume(dict(req, validation=adapter.validate(req), missing_units=["a|1"]))
    assert sources(r["kernel_dir"])[0] == "u/other-tables"


def test_complete_incomplete_and_resume(tmp_path):
    req = case(tmp_path, [rec(0, "x"), rec(0, "y"), rec(1, "x")], ["a|0", "a|1"])
    v = adapter.validate(req)
    assert v["status"] == "incomplete" and v["completed_units"] == ["a|0"]
    r = adapter.prepare_resume(dict(req, validation=v, missing_units=["a|1"]))
    assert r["status"] == "ready" and r["slug"].endswith("k0-r1")
    meta = json.loads((tmp_path / "k0-r1" / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_internet"] and "u/k0" in meta["kernel_sources"]


def test_errors_need_attention(tmp_path):
    bad = dict(dataset="a", seed=1, arm="y", error="boom")
    req = case(tmp_path, [rec(0, "x"), rec(0, "y"), rec(1, "x"), bad], ["a|0", "a|1"])
    v = adapter.validate(req)
    assert v["n_errors"] == 1
    r = adapter.prepare_resume(dict(req, validation=v, missing_units=["a|1"]))
    assert r["status"] == "needs_attention" and r["config_sha256"] == req["task"]["config_sha256"]


def test_all_units_complete(tmp_path):
    req = case(tmp_path, [rec(s, a) for s in (0, 1) for a in "xy"], ["a|0", "a|1"])
    assert adapter.validate(req)["status"] == "complete"


def test_ledger_downloads_only_the_files_the_adapter_reads():
    import re

    import push

    taken = [n for n in ("results.jsonl", "results.summary.json", "identity.json", "src/lab.cpp", "build/liblab.so", "zz9/unlisted-file.zz9")
             if re.search(push.OUTPUTS, n)]
    assert taken == ["results.jsonl", "results.summary.json", "identity.json"]


def test_resume_carries_the_records_of_a_failed_kernel(tmp_path, monkeypatch):
    """Kaggle mounts nothing from a kernel that ended in an error, so the script brings the records itself."""
    req = case(tmp_path, [rec(0, "x"), rec(0, "y"), rec(1, "x")], ["a|0", "a|1"])
    adapter.prepare_resume(dict(req, validation=adapter.validate(req), missing_units=["a|1"]))
    text = (tmp_path / "k0-r1" / "run.py").read_text()
    calls = {}
    monkeypatch.setitem(__import__("sys").modules, "lab", type("lab", (), dict(build=staticmethod(lambda *a: None))))
    monkeypatch.setitem(__import__("sys").modules, "bench", type("bench", (), dict(run=staticmethod(lambda *a, parent: calls.update(got=(parent / "results.jsonl").read_text())))))
    work = tmp_path / "work"
    work.mkdir()
    exec(compile(text.replace("/kaggle/working", str(work)), "run.py", "exec"), {"__name__": "__main__"})
    assert calls["got"] == (tmp_path / "out" / "results.jsonl").read_text()


def test_run_times_do_not_change_a_unit_when_declared_volatile(tmp_path):
    path = tmp_path / "r.jsonl"
    hashes = []
    for sec in (1.0, 2.0):
        path.write_text(json.dumps(rec(0, "x", sec=sec)) + "\n")
        hashes.append((adapter.read_units(path, ["x"])[0]["a|0"], adapter.read_units(path, ["x"], ["sec"])[0]["a|0"]))
    assert hashes[0][0] != hashes[1][0] and hashes[0][1] == hashes[1][1]


def test_threads_are_limited_before_numpy_is_imported(tmp_path):
    folder = push.write_kernel(tmp_path / "k", "k", dict(datasets=[], seeds=[0], arms=[], budget=1))
    lines = (folder / "run.py").read_text().split("\n")
    code = [i for i, line in enumerate(lines) if line.startswith(("import lab", "import numpy", "import repleafgbm", "    import repleafgbm"))]
    assert next(i for i, line in enumerate(lines) if "os.environ[v]" in line) < min(code)
