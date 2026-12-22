"""Assemble one self-contained private CPU kernel per shard and push it (no fitting here)."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
ACCOUNT = "masayakawamata"
DATA_KERNEL = f"{ACCOUNT}/repleaf-strong-data-1222"

TEMPLATE = '''import json, pathlib, sys, zlib, base64
W = pathlib.Path("/kaggle/working"); SRC = W / "src"; SRC.mkdir(exist_ok=True)
FILES = {files!r}
for n, t in FILES.items():
    (SRC / n).write_text(t)
sys.path.insert(0, str(SRC))
CFG = json.loads({cfg!r})
import lab
lab.build(W / "build", FILES["lab.cpp"])
import bench
if __name__ == "__main__":
    bench.run([tuple(x) for x in CFG["datasets"]], CFG["seeds"], [tuple(a) for a in CFG["arms"]], CFG["budget"])
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="module that defines ARMS")
    ap.add_argument("--wave", required=True)
    ap.add_argument("--manifest", required=True, help="dataset split file written by splits.py")
    ap.add_argument("--role", default="dev", choices=["dev", "holdout"])
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=float, default=5400)
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    arms = importlib.import_module(a.arms).ARMS
    sets = [r for r in json.loads(Path(a.manifest).read_text()) if r["role"] == a.role]
    # Largest tables first within a shard keeps the workers evenly loaded.
    sets.sort(key=lambda r: -r["cost"])
    files = {n: (HERE / n).read_text() for n in ("lab.cpp", "lab.py", "bench.py")}
    for s in range(a.shards):
        part = [(r["name"], r["task"]) for r in sets[s::a.shards]]
        slug = f"repleaf-strong-{a.wave}-s{s}"
        folder = Path(a.out) / slug
        folder.mkdir(parents=True, exist_ok=True)
        cfg = json.dumps(dict(datasets=part, seeds=a.seeds, arms=arms, budget=a.budget))
        code = TEMPLATE.format(files=files, cfg=cfg)
        (folder / "run.py").write_text(code)
        meta = dict(id=f"{ACCOUNT}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                    dataset_sources=[], competition_sources=[], kernel_sources=[DATA_KERNEL])
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        print(slug, "datasets", len(part), "arms", len(arms), "sha", hashlib.sha256(code.encode()).hexdigest()[:12], f"{len(code) / 1e3:.0f} kB")
        if a.push:
            r = subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], capture_output=True, text=True)
            print((r.stdout + r.stderr).strip().splitlines()[-1])


if __name__ == "__main__":
    main()
