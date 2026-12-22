"""Write self-contained private CPU kernels for one wave and a ledger plan (no fitting here)."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ACCOUNT = "masayakawamata"
DATA_KERNEL = f"{ACCOUNT}/repleaf-strong-data-1222"

TEMPLATE = '''import json, pathlib, sys
W = pathlib.Path("/kaggle/working"); SRC = W / "src"; SRC.mkdir(exist_ok=True)
FILES = {files!r}
for n, t in FILES.items():
    (SRC / n).write_text(t)
sys.path.insert(0, str(SRC))
CFG = json.loads({cfg!r})
(W / "identity.json").write_text(json.dumps(dict(config_sha256={cfg_sha!r})))
import lab
lab.build(W / "build", FILES["lab.cpp"])
import bench
if __name__ == "__main__":
    bench.run([tuple(x) for x in CFG["datasets"]], CFG["seeds"], [tuple(a) for a in CFG["arms"]], CFG["budget"])
'''


def sha(data) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def config_sha(cfg) -> str:
    return sha(json.dumps(cfg, sort_keys=True))


def write_kernel(folder: Path, slug: str, cfg: dict, parents=()) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    files = {n: (HERE / n).read_text() for n in ("lab.cpp", "lab.py", "bench.py")}
    (folder / "run.py").write_text(TEMPLATE.format(files=files, cfg=json.dumps(cfg), cfg_sha=config_sha(cfg)))
    (folder / "config.json").write_text(json.dumps(cfg))
    meta = dict(id=f"{ACCOUNT}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=[], competition_sources=[],
                kernel_sources=[DATA_KERNEL, *parents], model_sources=[])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="module that defines ARMS")
    ap.add_argument("--wave", required=True)
    ap.add_argument("--manifest", required=True, help="dataset split file written by splits.py")
    ap.add_argument("--role", default="dev", choices=["dev", "holdout"])
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=float, default=7200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = importlib.import_module(a.arms).ARMS
    sets = [r for r in json.loads(Path(a.manifest).read_text()) if r["role"] == a.role]
    sets.sort(key=lambda r: r["cost"])  # smallest tables first: running out of budget then costs the fewest tables
    protocol = sha("".join((HERE / n).read_text() for n in ("bench.py", "lab.py", "lab.cpp")))
    tasks = []
    for s in range(a.shards):
        part = sets[s::a.shards]
        cfg = dict(datasets=[(r["name"], r["task"]) for r in part], seeds=a.seeds, arms=arms, budget=a.budget)
        slug = f"repleaf-strong-{a.wave}-s{s}"
        folder = write_kernel(Path(a.out) / slug, slug, cfg)
        tasks.append(dict(task_id=slug, slug=f"{ACCOUNT}/{slug}", kernel_dir=str(folder.resolve()), run_now=True, accelerator="cpu",
                          expected_units=[f"{r['name']}|{k}" for k in a.seeds for r in part], protocol_sha256=protocol,
                          config_sha256=config_sha(json.loads(json.dumps(cfg))), source_sha256=sha((folder / "run.py").read_bytes()),
                          input_hashes={r["name"]: r["sha"] for r in part}))
        print(slug, "datasets", len(part), "arms", len(arms), f"{(folder / 'run.py').stat().st_size / 1e3:.0f} kB")
    # One plan per kernel, so that kernels can be registered one at a time under a shared CPU cap.
    for t in tasks:
        plan = dict(schema=1, plan_id=t["task_id"], account=ACCOUNT, project="repleafgbm",
                    policy=dict(allowed_accelerators=["cpu"], max_cpu=4, max_attempts=4, max_no_progress=2),
                    adapter_command=[sys.executable, str(HERE / "adapter.py")], tasks=[t])
        path = Path(a.out) / f"plan-{t['task_id']}.json"
        path.write_text(json.dumps(plan, indent=1))
        print(path)


if __name__ == "__main__":
    main()
