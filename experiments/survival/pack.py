"""Write one self-contained private CPU kernel of a survival run and its ledger plan (no fitting here)."""
from __future__ import annotations

import argparse
import base64
import gzip
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "strong"))
from push import ACCOUNT, OUTPUTS, config_sha, library_zip, sha  # noqa: E402

DATA = f"{ACCOUNT}/repleaf-survival-dev"
CODE = ("bench.py", "models.py", "candidates.py", "theories.py", "scoring.py")
TEMPLATE = '''import base64, glob, gzip, io, json, os, pathlib, subprocess, sys, warnings, zipfile
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):  # read once, when numpy is imported; one thread per worker
    os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
W = pathlib.Path("/kaggle/working"); SRC = pathlib.Path("/tmp/src"); SRC.mkdir(exist_ok=True)
FILES = {files!r}
for n, t in FILES.items():
    (SRC / n).write_text(t)
zipfile.ZipFile(io.BytesIO(base64.b64decode({lib!r}))).extractall(SRC)
sys.path.insert(0, str(SRC))
os.environ["PYTHONPATH"] = str(SRC)
CFG = json.loads({cfg!r})
DATA = next(pathlib.Path("/kaggle/input").rglob("survival.json")).parent
RECORDS = {records!r}
if RECORDS:
    (SRC / "parent.jsonl").write_bytes(gzip.decompress(base64.b64decode(RECORDS)))
if __name__ == "__main__":
    wheels = [str(p) for p in DATA.rglob("*.whl")]
    print(subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], capture_output=True, text=True))
    import repleafgbm, repleafgbm_native, catboost, sklearn, xgboost  # fail before any fit when something does not load
    if "sksurv" in json.dumps(CFG["arms"]):
        import sksurv.ensemble
        print("sksurv", sksurv.__version__)
    print("xgboost", xgboost.__version__, "catboost", catboost.__version__, "sklearn", sklearn.__version__, sys.version)
    (W / "identity.json").write_text(json.dumps(dict(config_sha256={cfg_sha!r})))
    import bench
    bench.run_all(DATA, [tuple(u) for u in CFG["units"]], [tuple(a) for a in CFG["arms"]], CFG["budget"], parent=[SRC / "parent.jsonl"] if RECORDS else None)
'''


def write_kernel(folder: Path, slug: str, cfg: dict, lib: bytes, files=None, records: bytes = b"") -> Path:
    """A restart passes ``files`` of its first attempt, so that it runs the same code whatever has changed here since."""
    if cfg["lib_sha256"] != sha(lib):
        raise ValueError("the library bundle does not match the configuration")
    files = files or {n: (HERE / n).read_text() for n in CODE}
    if cfg["code_sha256"] != sha(json.dumps(files, sort_keys=True)):
        raise ValueError("the code does not match the configuration")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "lib.zip").write_bytes(lib)
    (folder / "files.json").write_text(json.dumps(files))
    (folder / "run.py").write_text(TEMPLATE.format(files=files, lib=base64.b64encode(lib).decode(), cfg=json.dumps(cfg), cfg_sha=config_sha(cfg),
                                                   records=base64.b64encode(gzip.compress(records, mtime=0)).decode() if records else ""))
    (folder / "config.json").write_text(json.dumps(cfg))
    meta = dict(id=f"{ACCOUNT}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False,
                enable_internet=False, dataset_sources=[cfg["data"]], competition_sources=[], kernel_sources=[], model_sources=[])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return folder


def repeats(events: int) -> int:
    return 10 if events < 500 else 5 if events <= 2500 else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--wave", required=True)
    ap.add_argument("--manifest", required=True, help="survival.json of the tables")
    ap.add_argument("--role", choices=("dev", "holdout"), default="dev")
    ap.add_argument("--data", default=DATA, help="private dataset, owner/slug")
    ap.add_argument("--first-repeat", type=int, default=0, help="number of the first repeat; a new run takes repeats nobody has seen")
    ap.add_argument("--budget", type=float, default=36000)
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lib = library_zip(a.wheel)
    tables = sorted((r for r in json.loads(Path(a.manifest).read_text()) if r["role"] == a.role), key=lambda r: r["n"] * (r["d"] + 5))
    units = [[r["name"], a.first_repeat + k] for k in range(10) for r in tables if k < repeats(r["events"])]
    files = {n: (HERE / n).read_text() for n in CODE}
    cfg = dict(units=units, arms=json.loads(json.dumps(importlib.import_module(a.arms).ARMS)), budget=a.budget, volatile=["sec"], data=a.data,
               lib_sha256=sha(lib), code_sha256=sha(json.dumps(files, sort_keys=True)))
    slug = f"repleaf-survival-{a.wave}"
    folder = write_kernel(Path(a.out) / slug, slug, cfg, lib, files)
    task = dict(task_id=slug, slug=f"{ACCOUNT}/{slug}", kernel_dir=str(folder.resolve()), run_now=True, accelerator="cpu", output_file_pattern=OUTPUTS,
                expected_units=[f"{n}|{s}" for n, s in units], protocol_sha256=cfg["code_sha256"], config_sha256=config_sha(cfg),
                source_sha256=sha((folder / "run.py").read_bytes()), input_hashes={r["name"]: r["sha"] for r in tables})
    plan = dict(schema=1, plan_id="repleaf-strong-" + a.wave, account=ACCOUNT, project="/Users/kawamatamasaya/dev/repleafgbm",
                policy=dict(allowed_accelerators=["cpu"], max_cpu=4, max_attempts=4, max_no_progress=2),
                adapter_command=[sys.executable, str(HERE / "adapter.py")], tasks=[task])
    path = Path(a.out) / f"plan-{plan['plan_id']}.json"
    path.write_text(json.dumps(plan, indent=1))
    print(path, "units", len(units), "arms", len(cfg["arms"]), f"{(folder / 'run.py').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
