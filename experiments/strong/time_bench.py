"""tm1. Package with push.py --arms time_bench --wave tm1 --manifest time_tables.json
--data masayakawamata/repleaf-strong-data-dev3 --shards 1 --seeds 0 --budget 32400 --wheel ... --out ...

The controller never fits. Each timed arm (including its entire search/refit)
or separate profile runs in a fresh interpreter next to the bundled bench.py.
"""
import cProfile
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

THREADS = (1, 4)
NAMES = ("R_default", "R_full", "R_best", "C_default", "C_best20", "L_default", "X_default")
WORK = Path("/kaggle/working")


def arms():
    # Only the packager needs the recipe modules.
    from arms_final import SEARCH
    from arms_final2_lib import ARMS
    from arms_w1 import FULL

    return [("R_default", "repleaf", {}), ("R_full", "repleaf", FULL), ("R_best", *ARMS[0][1:]),
            ("C_default", "catboost", {}), ("C_best20", "search", dict(SEARCH, then="half refit")),
            ("L_default", "lightgbm", {}), ("X_default", "xgboost", {})]


def environment(threads):
    return {k: str(threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                      "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "REPLEAFGBM_NUM_THREADS")}


def threaded_bench(source):
    """Change only thread arguments in the bundled copy. Fail if a call site moves."""
    for old, new, count in [
        ('for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):\n    os.environ[_v] = "1"',
         'THREADS = int(os.environ["OMP_NUM_THREADS"])', 1),
        ('"thread_count": 1', '"thread_count": THREADS', 1),
        ('cat_features=c)', 'cat_features=c, thread_count=THREADS)', 3),
        ('prediction_type="RawFormulaVal"', 'prediction_type="RawFormulaVal", thread_count=THREADS', 1),
        ('"num_threads": 1', '"num_threads": THREADS', 1),
        ('raw_score=True', 'raw_score=True, num_threads=THREADS', 1),
        ('"nthread": 1', '"nthread": THREADS', 1),
        ('nthread=1', 'nthread=THREADS', 1),
    ]:
        if source.count(old) != count:
            raise ValueError(f"check bench.py thread setting: {old}")
        source = source.replace(old, new)
    return source


def order(name, threads):
    rng = random.Random(f"tm1/{name}/{threads}")
    seq = list(NAMES) + [a for a in NAMES if a != "C_best20"]
    while True:
        rng.shuffle(seq)
        if all(a != b for a, b in zip(seq, seq[1:])):
            break
    return [(a, 1 + int(a in seq[:i])) for i, a in enumerate(seq)]


def schedule(datasets):
    names = [n for n, _ in datasets]  # manifest order, by n*d
    profiles = {names[0], names[len(names) // 2], names[-1]}
    for name, task in datasets:
        for threads in THREADS:
            seq = order(name, threads)
            if threads == 1 and name in profiles:
                seq.append(("R_best", 0))  # separate process, never a timing
            yield f"{name}|{threads}", [dict(dataset=name, task=task, seed=0, threads=threads, arm=a, repeat=r, position=i)
                                        for i, (a, r) in enumerate(seq, 1)]


def checked(rows, datasets):
    """Share exact row identities and completeness checks across resume, ledger and verdict."""
    units = dict(schedule(datasets))
    seen = {}
    for row in rows:
        unit = f"{row['dataset']}|{row['threads']}"
        i = row["position"]
        if unit not in units or not 1 <= i <= len(units[unit]) or (unit, i) in seen:
            raise ValueError(f"unexpected or duplicate row {unit} position {i}")
        want = units[unit][i - 1]
        if "error" in row or any(row.get(k) != v for k, v in want.items()):
            raise ValueError(f"wrong or failed fit {want}")
        if row["repeat"]:
            if (not all(math.isfinite(row[k]) and row[k] > 0 for k in ("sec", "cpu_sec", "peak_bytes"))
                    or not all(math.isfinite(row[k]) for k in ("valid", "test", "rounds"))
                    or row["rayon"] not in (None, row["threads"])):
                raise ValueError(f"invalid timing {want}")
        elif (len(row["profile"]) != 25 or not row["groups"]
              or not all(math.isfinite(v) and v >= 0 for v in row["groups"].values())
              or not all(f.get("file") and f.get("name") and "line" in f for f in row["profile"])
              or not all(math.isfinite(f[k]) and f[k] >= 0 for f in row["profile"] for k in ("own", "cumulative"))):
            raise ValueError(f"invalid profile {want}")
        seen[unit, i] = row
    complete = {u: [seen[u, i] for i in range(1, len(seq) + 1)] for u, seq in units.items()
                if all((u, i) in seen for i in range(1, len(seq) + 1))}
    return complete, seen


def group(file, name):
    if file == "histogram.py" or "bin_extra_columns" in name:
        return "binning"
    if "histogram" in name or name == "_child_hists":
        return "histogram"
    if file in ("linear_terms.py", "split_pairs.py", "pair_growth.py"):
        return "lines" if file == "linear_terms.py" else "pairs"
    if file == "leaf_models.py" or "leaf_" in name:
        return "leaves"
    if file == "prediction.py" or "predict" in name or "apply_tree" in name or name in ("apply", "_apply_numpy", "_apply_with_pairs"):
        return "prediction"
    if file in ("splitter.py", "tree.py", "numpy_backend.py", "rust_backend.py") or any(
            s in name for s in ("find_best_split", "level_gains", "level_set_gains", "partition_rows")):
        return "split search"
    return "rest"


def profile(fn, args):
    prof = cProfile.Profile()
    prof.runcall(fn, *args)
    prof.create_stats()
    functions, groups = [], {}
    for (path, line, name), (_, _, own, cumulative, _) in prof.stats.items():
        file = Path(path).name
        functions.append(dict(file=file, line=line, name=name, own=own, cumulative=cumulative))
        key = group(file, name)
        groups[key] = groups.get(key, 0) + own  # all functions, no double counting
    return dict(profile=sorted(functions, key=lambda f: -f["own"])[:25], groups=groups)


def worker(job, family, params):
    import bench
    import numpy as np

    name, task = job["dataset"], job["task"]
    X, y, cat = bench.load(name)
    tr, va, te = bench.split(len(y), y, task, 0)
    ix = np.concatenate((tr, va, te))
    n, v = len(tr), len(va)
    k = int(y.max()) + 1 if task == "multiclass" else 1
    p = bench.resolve(bench.of_cell(params, f"{name}/0"), task)
    args = (X[ix], y[ix], cat, n, v, task, k, 0, p)
    fn = bench.WRAPPERS.get(family) or bench.RIVALS[family]
    # A single tiny fit imports the trainer and initializes its pools. No shared fits.
    trainer = {"refit": "repleaf", "search": "catboost"}.get(family, family)
    warm = dict(p["member"][1]) if family == "refit" else dict(p) if family == "repleaf" else {}
    warm.pop("n_estimators", None)
    warm.pop("early_stopping_rounds", None)
    rounds, patience = bench.ROUNDS, bench.PATIENCE
    bench.ROUNDS, bench.PATIENCE = 2, 2
    rng = np.random.default_rng(0)
    labels = rng.normal(size=160) if task == "regression" else np.arange(160) % max(k, 2)
    bench.RIVALS[trainer](rng.normal(size=(160, 4)), labels, np.zeros(4, bool), 96, 32, task, k, 0, warm)
    bench.ROUNDS, bench.PATIENCE = rounds, patience
    bench._FITS.clear()
    if any(os.environ[k] != v for k, v in environment(job["threads"]).items()):
        raise ValueError("thread settings changed during import or warm-up")
    if not job["repeat"]:
        return profile(fn, args)
    wall, cpu = time.perf_counter(), time.process_time()
    raw, it, *extra = fn(*args)
    sec, cpu_sec = time.perf_counter() - wall, time.process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    read = getattr(sys.modules.get("repleafgbm_native"), "current_num_threads", None)
    return dict(sec=sec, cpu_sec=cpu_sec, peak_bytes=peak, rounds=int(it), rayon=read() if read else None,
                valid=bench.score(task, args[1][n:n+v], raw[:v])[0], test=bench.score(task, args[1][n+v:], raw[v:])[0],
                **(extra[0] if extra else {}))


def launch(job, recipe, timeout):
    result = subprocess.check_output([sys.executable, __file__, json.dumps([job, *recipe])],
                                     env=os.environ | environment(job["threads"]), text=True, timeout=timeout)
    return json.loads(result.splitlines()[-1])


def run(cfg, parent=None, stop_sec=41400):
    start = time.monotonic()
    path = WORK / "results.jsonl"
    old = Path(parent) / path.name if parent else path
    datasets = cfg["datasets"]
    recipes = {a: (f, p) for a, f, p in cfg["arms"]}
    rows = list(map(json.loads, old.read_text().splitlines())) if old.exists() else []
    complete, _ = checked(rows, datasets)  # an unfinished unit starts again: its fits must share one machine
    path.write_text("".join(json.dumps(r) + "\n" for seq in complete.values() for r in seq))
    units = dict(schedule(datasets))
    errors = 0
    with path.open("a") as fh:
        for u, seq in units.items():
            if u in complete:
                continue
            if time.monotonic() - start >= cfg["budget"]:
                break
            for job in seq:
                print(round(time.monotonic() - start), u, job["position"], job["arm"], flush=True)
                try:
                    row = job | launch(job, recipes[job["arm"]], max(0, stop_sec - (time.monotonic() - start)))
                except subprocess.TimeoutExpired:
                    break
                except subprocess.CalledProcessError as exc:
                    row = job | dict(error=f"worker exit {exc.returncode}")
                    errors += 1
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if errors:
                    break
            else:
                complete[u] = seq
                continue
            break
    summary = dict(cells=len(units), done=len(complete), errors=errors, complete=len(complete) == len(units),
                   sec=round(time.monotonic() - start))
    (WORK / "results.summary.json").write_text(json.dumps(summary))
    print(summary)


if __name__ == "__main__":
    print(json.dumps(worker(*json.loads(sys.argv[1]))))
