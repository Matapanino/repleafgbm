"""The packed script runs, is stopped, restarted, and ends with every unit, on two made-up tables."""
import json
import os
import subprocess
import sys

import adapter
import numpy as np
import pytest
import pack
from smoke import table


@pytest.mark.skipif(sys.platform != "darwin" and sys.platform != "linux", reason="needs a shell")
def test_a_run_that_was_cut_short_is_finished_by_its_restart(tmp_path):
    data, home = tmp_path / "input" / "tables", tmp_path / "working"
    data.mkdir(parents=True), home.mkdir()
    for i in range(2):
        X, cat, y = table(i, 200)
        np.savez_compressed(data / f"t{i}.npz", X=X.astype(np.float32), cat=np.array(cat, bool), y=y)
    (data / "survival.json").write_text("[]")
    files, lib = {n: (pack.HERE / n).read_text() for n in pack.CODE}, pack.library_zip(None)
    units = [["t0", 0], ["t1", 0], ["t0", 1]]
    cfg = dict(units=units, arms=[["ridge", "ridge", {}], ["log", "repleaf", dict(loss="coxmm", log_leaf=True)], ["broken", "ridge", dict(oops=1)], ["worse", "nothing", {}]],
               budget=1e-9, volatile=["sec"], data="x/y", lib_sha256=pack.sha(lib), code_sha256=pack.sha(json.dumps(files, sort_keys=True)))

    def execute(folder, budget):
        s = (folder / "run.py").read_text().replace("/kaggle/working", str(home)).replace("/tmp/src", str(tmp_path / "src")).replace("/kaggle/input", str(tmp_path / "input"))
        s = s.replace("import repleafgbm, repleafgbm_native, catboost, sklearn, xgboost", "import repleafgbm, catboost, sklearn, xgboost").replace('CFG["budget"]', str(budget))
        s = s.replace('"/kaggle/working"', repr(str(home)))
        s = s.replace("import bench\n", f"import bench; bench.WORK = pathlib.Path({str(home)!r})\n").replace("else None)", f"else None, work=pathlib.Path({str(home)!r}))")
        p = tmp_path / f"{folder.name}.py"
        p.write_text(s)
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, env={**os.environ, "PYTHONWARNINGS": "ignore"})
        assert r.returncode == 0, r.stderr[-2000:]

    first = pack.write_kernel(tmp_path / "k" / "slug", "slug", cfg, lib, files)
    task = dict(kernel_dir=str(first), expected_units=[f"{n}|{s}" for n, s in units], protocol_sha256="p", input_hashes={}, config_sha256=pack.config_sha(cfg))
    request = dict(task=task, output_dir=str(home), attempt=dict(source_sha256="s"))
    execute(first, 0.01)
    v = adapter.validate(request)
    assert v["status"] == "incomplete" and v["n_errors"] == 0 and len(v["completed_units"]) < 3
    after = adapter.prepare_resume(dict(request, validation=v, missing_units=[]))
    assert after["status"] == "ready"
    execute(tmp_path / "k" / "slug-r1", 100)
    w = adapter.validate(request)
    assert w["status"] == "complete"
    assert all(w["unit_hashes"][u] == h for u, h in v["unit_hashes"].items())
    rows = [json.loads(line) for line in (home / "results.jsonl").read_text().splitlines()]
    worse = [r for r in rows if r["arm"] == "worse"]
    assert all("KeyError" in f["failed"] and f["c"] == 0.5 and f["ibs"] == f["ibs_km"] for r in worse for f in r["folds"])
    assert len(rows) == 12
