"""Ledger adapter for data kernels: one unit, done when the table list is there, long enough and free of copies."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from adapter import sha


def validate(req):
    task, out = req["task"], Path(req["output_dir"])
    path, least = (out / "dev3.json", 90) if (out / "dev3.json").exists() else (out / "dev2.json", 30)
    rows = json.loads(path.read_text())
    over = json.loads((out / "overlap.json").read_text())
    dev = [r for r in rows if r["role"] == "dev"]
    copies = {o["new"] for o in over if o["same"] and o["side"] == "old"}
    ok = len(dev) >= least and all(r["sha"] for r in dev) and not copies & {r["name"] for r in dev}
    digest = sha(path.read_bytes())
    units = {u: digest for u in task["expected_units"]} if ok else {}
    return dict(status="complete" if ok else "incomplete", completed_units=sorted(units), unit_hashes=units,
                protocol_sha256=task["protocol_sha256"], input_hashes=task["input_hashes"], config_sha256=task["config_sha256"],
                source_sha256=req["attempt"]["source_sha256"], checkpoint=dict(path=path.name, sha256=digest),
                artifacts={path.name: digest}, errors=[f"{r['name']}: {r['why']}" for r in rows if r.get("why")][:20], n_errors=0)


def prepare_resume(req):
    v = req["validation"]
    return dict({k: v[k] for k in ("protocol_sha256", "input_hashes", "config_sha256")}, status="needs_attention", reason="DATA_RULES",
                detail="; ".join(v["errors"])[:1500])


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps({"validate": validate, "prepare_resume": prepare_resume}[request["action"]](request)))
