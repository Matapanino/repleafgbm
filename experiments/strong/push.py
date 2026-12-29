"""Write self-contained private CPU kernels for one wave and a ledger plan (no fitting here)."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
ACCOUNT = "masayakawamata"
DATA_KERNEL = f"{ACCOUNT}/repleaf-strong-data-1222"
#: All that adapter.py reads; the ledger downloads nothing else from a kernel.
OUTPUTS = r"^(results\.jsonl|results\.summary\.json|identity\.json)$"

TEMPLATE = '''import json, os, pathlib, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):  # read once, when numpy is imported; one thread per worker
    os.environ[v] = "1"
W = pathlib.Path("/kaggle/working"); SRC = W / "src"; SRC.mkdir(exist_ok=True)
FILES = {files!r}
for n, t in FILES.items():
    (SRC / n).write_text(t)
sys.path.insert(0, str(SRC))
LIB = {lib!r}
if LIB:
    import base64, io, zipfile
    zipfile.ZipFile(io.BytesIO(base64.b64decode(LIB))).extractall(SRC)
    import repleafgbm, repleafgbm_native  # fail before any fit when the bundle does not load
CFG = json.loads({cfg!r})
RECORDS = {records!r}
if RECORDS:
    import base64, gzip
    (SRC / "parent").mkdir(exist_ok=True)
    (SRC / "parent" / "results.jsonl").write_bytes(gzip.decompress(base64.b64decode(RECORDS)))
(W / "identity.json").write_text(json.dumps(dict(config_sha256={cfg_sha!r})))
CPU = pathlib.Path("/proc/cpuinfo")
print([x for x in CPU.read_text().splitlines() if x.startswith("model name")][:1] if CPU.exists() else "cpu unknown")
import lab
lab.build(W / "build", FILES["lab.cpp"])
import bench
if __name__ == "__main__":
    bench.run([tuple(x) for x in CFG["datasets"]], CFG["seeds"], [tuple(a) for a in CFG["arms"]], CFG["budget"], parent=SRC / "parent" if RECORDS else None)
'''


def sha(data) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def config_sha(cfg) -> str:
    return sha(json.dumps(cfg, sort_keys=True))


def library_zip(wheel) -> bytes:
    """The working-tree library plus the native module of ``wheel``, as a reproducible zip."""
    src = HERE.parents[1] / "src"
    files = {str(p.relative_to(src)): p.read_bytes() for p in sorted((src / "repleafgbm").rglob("*.py"))}
    if wheel:
        z = zipfile.ZipFile(wheel)
        files |= {n: z.read(n) for n in z.namelist() if n.startswith("repleafgbm_native/") or n.endswith(".so")}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in sorted(files):
            z.writestr(zipfile.ZipInfo(name), files[name], zipfile.ZIP_LZMA)  # Kaggle takes at most 1 MB of source
    return out.getvalue()


def write_kernel(folder: Path, slug: str, cfg: dict, parents=(), lib: bytes = b"", records: bytes = b"") -> Path:
    """``records`` are the finished results of an earlier attempt, carried inside the script.

    ``lib`` (see library_zip) is unpacked next to the runner; its hash belongs to the config."""
    if cfg.get("lib_sha256", "") != (sha(lib) if lib else ""):
        raise ValueError("the library bundle does not match the configuration")
    folder.mkdir(parents=True, exist_ok=True)
    if lib:
        (folder / "lib.zip").write_bytes(lib)
    files = {n: (HERE / n).read_text() for n in ("lab.cpp", "lab.py", "bench.py", "cat_rule.py")}
    template = TEMPLATE
    if cfg.get("runner") == "tm1":
        import time_bench

        files = {"bench.py": time_bench.threaded_bench(files["bench.py"]), "time_bench.py": (HERE / "time_bench.py").read_text()}
        template = TEMPLATE.split("import lab\n")[0] + """if not hasattr(repleafgbm_native, "level_gains"):
    raise SystemExit("an old native part would be timed on its slow path")
import time_bench
if __name__ == "__main__":
    time_bench.run(CFG, parent=SRC / "parent" if RECORDS else None)
"""
    (folder / "run.py").write_text(template.format(files=files, lib=base64.b64encode(lib).decode(), cfg=json.dumps(cfg), cfg_sha=config_sha(cfg),
                                                   records=base64.b64encode(gzip.compress(records, mtime=0)).decode() if records else ""))
    (folder / "config.json").write_text(json.dumps(cfg))
    meta = dict(id=f"{ACCOUNT}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=[], competition_sources=[],
                kernel_sources=[cfg.get("data", DATA_KERNEL), *parents], model_sources=[])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="module that defines ARMS")
    ap.add_argument("--wave", required=True)
    ap.add_argument("--manifest", required=True, help="dataset split file written by splits.py")
    ap.add_argument("--role", default="dev", choices=["dev", "holdout"])
    ap.add_argument("--data", default=DATA_KERNEL, help="kernel whose output holds the tables of the manifest")
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=float, default=7200)
    ap.add_argument("--wheel", help="also bundle the library, with the native module of this wheel")
    ap.add_argument("--records", help="finished results of the same arms to carry over; their cells are not fitted again")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lib = library_zip(a.wheel) if a.wheel else b""
    timing = a.arms == "time_bench"
    if timing:
        import time_bench

        if a.shards != 1 or a.seeds != [0] or not a.wheel or not Path(a.wheel).name.startswith("repleafgbm_native-0.5.0-cp313"):
            ap.error("tm1 requires --shards 1 --seeds 0 --wheel <repleafgbm_native-0.5.0-cp313...>")
        if a.data == DATA_KERNEL:
            a.data = f"{ACCOUNT}/repleaf-strong-data-dev3"
        arms = time_bench.arms()
    else:
        arms = importlib.import_module(a.arms).ARMS
    sets = [r for r in json.loads(Path(a.manifest).read_text()) if r["role"] == a.role]
    sets.sort(key=lambda r: r["cost"])  # smallest tables first: running out of budget then costs the fewest tables
    protocol = sha("".join((HERE / n).read_text() for n in ("bench.py", "lab.py", "lab.cpp")))
    if timing:
        sets.sort(key=lambda r: r["n"] * r["d"])
        protocol = sha(time_bench.threaded_bench((HERE / "bench.py").read_text()) + (HERE / "time_bench.py").read_text())
    tasks = []
    for s in range(a.shards):
        part = sets[s::a.shards]
        cfg = dict(datasets=[(r["name"], r["task"]) for r in part], seeds=a.seeds, arms=arms, budget=a.budget, volatile=["sec"])
        if timing:
            cfg.update(runner="tm1", volatile=[])
        if lib:
            cfg["lib_sha256"] = sha(lib)
        if a.data != DATA_KERNEL:  # part of the configuration, so that a restart reads the same tables
            cfg["data"] = a.data
        slug = f"repleaf-strong-{a.wave}-s{s}"
        folder = write_kernel(Path(a.out) / slug, slug, cfg, lib=lib, records=Path(a.records).read_bytes() if a.records else b"")
        tasks.append(dict(task_id=slug, slug=f"{ACCOUNT}/{slug}", kernel_dir=str(folder.resolve()), run_now=True, accelerator="cpu",
                          output_file_pattern=OUTPUTS,
                          expected_units=[f"{r['name']}|{k}" for k in a.seeds for r in part], protocol_sha256=protocol,
                          config_sha256=config_sha(json.loads(json.dumps(cfg))), source_sha256=sha((folder / "run.py").read_bytes()),
                          input_hashes={r["name"]: r["sha"] for r in part}))
        if timing:
            tasks[-1]["expected_units"] = [u for u, _ in time_bench.schedule(cfg["datasets"])]
        print(slug, "datasets", len(part), "arms", len(arms), f"{(folder / 'run.py').stat().st_size / 1e3:.0f} kB")
    # One plan per kernel, so that kernels can be registered one at a time under a shared CPU cap.
    for t in tasks:
        plan = dict(schema=1, plan_id=t["task_id"], account=ACCOUNT, project="/Users/kawamatamasaya/dev/repleafgbm",  # the ledger authorises slots by this path
                    policy=dict(allowed_accelerators=["cpu"], max_cpu=4, max_attempts=4, max_no_progress=2),
                    adapter_command=[sys.executable, str(HERE / "adapter.py")], tasks=[t])
        path = Path(a.out) / f"plan-{t['task_id']}.json"
        path.write_text(json.dumps(plan, indent=1))
        print(path)


if __name__ == "__main__":
    main()
