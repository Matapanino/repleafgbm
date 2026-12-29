"""Ledger adapter of the survival runs: checks outputs and prepares restarts. Never fits a model."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def sibling(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strong = sibling(HERE.parent / "strong" / "adapter.py", "strong_adapter")
validate = strong.validate


def prepare_resume(req):
    v = req["validation"]
    same = {k: v[k] for k in ("protocol_sha256", "input_hashes", "config_sha256")}
    if v.get("n_errors"):
        return dict(same, status="needs_attention", reason="ARM_ERRORS", detail="; ".join(v["errors"])[:1500])
    first = Path(req["task"]["kernel_dir"])
    slug = f"{first.name}-r{len(list(first.parent.glob(first.name + '-r*'))) + 1}"
    sys.path.insert(0, str(HERE.parent / "strong"))
    pack = sibling(HERE / "pack.py", "survival_pack")
    folder = pack.write_kernel(first.parent / slug, slug, json.loads((first / "config.json").read_text()), (first / "lib.zip").read_bytes(),
                               json.loads((first / "files.json").read_text()), (Path(req["output_dir"]) / "results.jsonl").read_bytes())
    return dict(same, status="ready", slug=f"{pack.ACCOUNT}/{slug}", kernel_dir=str(folder), source_sha256=strong.sha((folder / "run.py").read_bytes()),
                completed_units=v["completed_units"], unit_hashes=v["unit_hashes"], missing_units=req["missing_units"], checkpoint_parent_sha256=v["checkpoint"]["sha256"])


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps({"validate": validate, "prepare_resume": prepare_resume}[request["action"]](request)))
