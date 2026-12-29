"""Freeze the third set from OpenML, with both earlier kernels mounted.

From experiments/strong run python3 data_dev3.py --bundle > kernel.py
and use kernel.py alone in an internet-enabled private CPU script kernel.
The two previous kernels must provide all 91 + 52 npz files. The local plan
uses OpenML source rows, prepared predictor counts and explicit targets.
openml_target records the API default (possibly absent). For a different
target, exclude the default and related outcomes. missing_value marks a
source's missing response code. Dates stored as strings remain categorical.

Eligibility fixed before evaluating any trainer:
* Real observations, one per origin including earlier reserves/skips. No
  simulations, Playground, pixels, raw time series, forecasting or text bags.
  Collapse variants by provenance first. Omit ambiguous sources and targets.
* Exclude promotional releases compiled by companies to advertise their
  own data or products without an independent source.
* One explicit response. Use OpenML predictors excluding identifiers,
  alternative outcomes, downstream quantities, leakage and free prose.
  Where necessary freeze an explicit predictor list. Use native categorical
  and string fields, never bin numbers to meet a quota.
* At least 667 labelled rows, finite nonconstant response, correct task,
  at least 20 per class and one_split residual above .01. Apply dev2's
  sampling, feature filters and overlap rules unchanged. Reject direct copies.
* Require at least four prepared predictors. For regression, the largest
  floor(n / 100) squared deviations may account for at most 60% of total
  squared deviation, checked before rounding.
* Size cells use source rows (<1500, <5000, <15000, larger). First eligible
  reserve in plan order within cell. Report any gaps. Count categorical
  majorities strictly above half and high cardinality strictly above 250
  observed levels after preparation, among final dev tables only.
"""

import hashlib
import io
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

# Local inputs
from data_dev2 import B, M, final, one_split, overlap, prepare
from splits import DROP

HERE = Path(__file__).parent
PLAN = json.loads((HERE / "dev3_plan.json").read_text())
PREVIOUS = [r["name"] for f in ("splits.json", "dev2.json")
            for r in json.loads((HERE / f).read_text()) if "error" not in r] + sorted(DROP)


def bundle():
    """Inline the original helpers, constants and input manifests in one script."""
    import inspect
    import data_dev2 as base

    source = Path(__file__).read_text()
    header, rest = source.split("# Local inputs\n", 1)
    helpers = (prepare, one_split, base.sig, base.columns, base.shared_rows, overlap, final)
    constants = ("R", "B", "M", "MAX_ROWS", "STUMP", "MIN_CLASS", "MIN_TRAIN")
    return "\n".join([
        header, *(f"{k} = {getattr(base, k)!r}" for k in constants),
        *(inspect.getsource(f) for f in helpers),
        f"PLAN = {PLAN!r}", f"PREVIOUS = {PREVIOUS!r}",
        rest.split("# Kernel\n", 1)[1].split("# Entry\n", 1)[0],
        'if __name__ == "__main__":\n    main()',
    ])


# Kernel
MIN_PREDICTORS = 4
MAX_TOP1 = 0.6


def fetch(did):
    """Use the public OpenML parquet mirror to preserve nominal and string fields."""
    url = f"https://data.openml.org/datasets/{did // 10000:04d}/{did:04d}/dataset_{did}.pq"
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "python-urllib"}), timeout=90) as response:
                return pd.read_parquet(io.BytesIO(response.read()))
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def stratum(d, n_cat, levels):
    if 2 * n_cat <= d:
        return "other"
    return "cat_major_high" if levels > 250 else "cat_major"


def quotas(rows):
    """Count high-cardinality majorities in both nested quotas."""
    dev = [r for r in rows if r["role"] == "dev"]
    counts = dict(dev=len(dev), cat_major=sum(r["stratum"] != "other" for r in dev),
                  cat_major_high=sum(r["stratum"] == "cat_major_high" for r in dev))
    goals = dict(dev=100, cat_major=30, cat_major_high=10)
    return dict(counts, shortfall={k: max(0, n - counts[k]) for k, n in goals.items()})


def freeze(spec, data):
    """Measure the manifest fields on the prepared table."""
    head = {k: spec[k] for k in ("id", "name", "task", "role", "cell", "target")}
    task = head["task"]
    try:
        X = fetch(head["id"])
        if len(X) != spec["rows"]:
            raise ValueError("OpenML row count changed")
        if "missing_value" in spec:
            X = X.replace(spec["missing_value"], np.nan)
        y = X.pop(head["target"])
        X = X[spec["keep"]] if "keep" in spec else X.drop(columns=spec.get("drop", []))
        A, yy, cat, k, n0 = prepare(X, y, task)
        if not np.isfinite(yy).all() or np.unique(yy).size < 2:
            raise ValueError("invalid target")
        if (task == B and k != 2) or (task == M and k < 3):
            raise ValueError("unexpected number of classes")
        if any(np.array_equal(v, yy) for v in A.T):
            raise ValueError("feature copies target")
        levels = max((np.unique(v[~np.isnan(v)]).size for v in A.T[cat]), default=0)
        d, nc = A.shape[1], int(cat.sum())
        if d < MIN_PREDICTORS:
            raise ValueError(f"too few predictors: {d}")
        top1 = None
        if not k:
            e = np.sort((yy - yy.mean()) ** 2)[::-1]
            top1 = float(e[:max(len(e) // 100, 1)].sum() / e.sum())
            if top1 > MAX_TOP1:
                raise ValueError(f"top1 too large: {top1}")
            top1 = round(top1, 4)
        record = dict(head, n_orig=n0, n=len(yy), d=d, n_cat=nc, max_levels=levels,
                      stratum=stratum(d, nc, levels), nan=float(np.isnan(A).mean()), classes=k,
                      sha=hashlib.sha256(A.tobytes() + yy.tobytes()).hexdigest()[:16],
                      one_split=round(one_split(A, yy, cat, task), 5),
                      min_class=int(np.bincount(yy.astype(int)).min()) if k else None,
                      top1=top1)
        np.savez_compressed(data / (head["name"] + ".npz"), X=A, y=yy, cat=cat)
        return record
    except Exception as exc:
        return dict(head, error=f"{type(exc).__name__}: {exc}"[:300])


def load(path):
    with np.load(path) as arrays:
        return dict(arrays)


def main(work="/kaggle/working", old_dir="/kaggle/input", plan=PLAN, previous=PREVIOUS):
    """Require both complete inputs before downloading any new table."""
    work = Path(work)
    paths = {}
    for path in Path(old_dir).rglob("*.npz"):
        if path.stem in previous:
            if path.stem in paths:
                raise ValueError(f"ambiguous previous table: {path.stem}")
            paths[path.stem] = path
    missing = set(previous) - paths.keys()
    if missing:
        raise ValueError(f"missing earlier tables: {sorted(missing)}")
    if any(r["name"] in paths for r in plan):
        raise ValueError("a name is used twice")

    data = work / "data"
    data.mkdir(parents=True, exist_ok=True)
    recs = []
    for spec in plan:
        r = freeze(spec, data)
        recs.append(r)
        print(len(recs), "/", len(plan), r["name"], r.get("error", r.get("stratum")), flush=True)
        (work / "manifest.json").write_text(json.dumps(recs, indent=1))
    new = {r["name"]: load(data / (r["name"] + ".npz")) for r in recs if "error" not in r}
    old = {name: load(paths[name]) for name in previous}
    print("checking overlap", len(new), "new,", len(old), "earlier", flush=True)
    over = overlap(new, old)
    (work / "overlap.json").write_text(json.dumps(over, indent=1))
    rows, gaps = final(recs, over)
    (work / "dev3.json").write_text(json.dumps(rows, indent=1))
    print("skipped", {r["name"]: r["why"] for r in rows if r["why"]})
    print("unfilled cells", gaps)
    print("final quotas", json.dumps(quotas(rows)))
    return rows, gaps


# Entry
if __name__ == "__main__":
    if sys.argv[1:] == ["--bundle"]:
        print(bundle())
    else:
        main()
