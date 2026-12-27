"""Ledger adapter: validates benchmark outputs and prepares resumes. Never fits a model."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_units(path: Path, arms: list[str], volatile=()):
    """Group records by dataset|seed; a unit counts once every arm has a finite score.

    Fields in ``volatile`` (run times) stay out of the hash: a cell that is fitted again is still the same result.
    """
    units: dict[str, dict] = {}
    errors = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "error" in r:
            errors.append(f"{r['dataset']}|{r['seed']}|{r['arm']}: {r['error'][-160:]}")
            continue
        units.setdefault(f"{r['dataset']}|{r['seed']}", {})[r["arm"]] = r
    good = {}
    for u, recs in units.items():
        if set(recs) == set(arms) and all(math.isfinite(r["valid"]) and math.isfinite(r["test"]) for r in recs.values()):
            good[u] = sha(json.dumps([{k: v for k, v in recs[a].items() if k not in volatile} for a in sorted(recs)], sort_keys=True).encode())
    return good, errors


def validate(req):
    task, out = req["task"], Path(req["output_dir"])
    cfg = json.loads((Path(task["kernel_dir"]) / "config.json").read_text())
    path = out / "results.jsonl"
    if cfg.get("runner") == "tm1":
        import time_bench

        try:
            units, _ = time_bench.checked(map(json.loads, path.read_text().splitlines()), cfg["datasets"])
            good = {u: sha(json.dumps(rows, sort_keys=True).encode()) for u, rows in units.items()}
            errors = []
        except (KeyError, TypeError, ValueError) as exc:
            good, errors = {}, [str(exc)]
    else:
        good, errors = read_units(path, [a[0] for a in cfg["arms"]], cfg.get("volatile", ()))
    good = {u: h for u, h in good.items() if u in task["expected_units"]}
    ran = json.loads((out / "identity.json").read_text())
    if ran["config_sha256"] != task["config_sha256"]:
        raise SystemExit("the kernel ran a different configuration")
    digest = sha(path.read_bytes())
    done = set(good) == set(task["expected_units"])
    return dict(status="complete" if done else "incomplete", completed_units=sorted(good), unit_hashes=good,
                protocol_sha256=task["protocol_sha256"], input_hashes=task["input_hashes"], config_sha256=task["config_sha256"],
                source_sha256=req["attempt"]["source_sha256"], checkpoint=dict(path="results.jsonl", sha256=digest),
                artifacts={"results.jsonl": digest}, errors=errors[:20], n_errors=len(errors))


def prepare_resume(req):
    v = req["validation"]
    same = {k: v[k] for k in ("protocol_sha256", "input_hashes", "config_sha256")}
    if v.get("n_errors"):
        return dict(same, status="needs_attention", reason="ARM_ERRORS", detail="; ".join(v["errors"])[:1500])
    import push

    task = req["task"]
    first = Path(task["kernel_dir"])
    n = len(list(first.parent.glob(first.name + "-r*"))) + 1
    slug = f"{first.name}-r{n}"
    parent = req["attempt"]["slug"]
    lib = (first / "lib.zip").read_bytes() if (first / "lib.zip").exists() else b""
    folder = push.write_kernel(first.parent / slug, slug, json.loads((first / "config.json").read_text()), parents=[parent], lib=lib,
                               records=(Path(req["output_dir"]) / "results.jsonl").read_bytes())
    return dict(same, status="ready", slug=f"{push.ACCOUNT}/{slug}", kernel_dir=str(folder),
                source_sha256=sha((folder / "run.py").read_bytes()),
                completed_units=v["completed_units"], unit_hashes=v["unit_hashes"], missing_units=req["missing_units"],
                checkpoint_parent_sha256=v["checkpoint"]["sha256"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    request = json.load(sys.stdin)
    print(json.dumps({"validate": validate, "prepare_resume": prepare_resume}[request["action"]](request)))
