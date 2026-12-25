"""Run arms on tables: one record per (table, repeat, arm), holding the scores of the three test folds. Resumable by record."""
from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

FOLDS = 3
WORK = Path("/kaggle/working")


def folds(y, k, seed):
    """Fold numbers with the events spread evenly."""
    r = np.random.default_rng(seed)
    out = np.empty(len(y), int)
    for rows in (np.flatnonzero(y > 0), np.flatnonzero(y < 0)):
        out[r.permutation(rows)] = (np.arange(len(rows)) + r.integers(k)) % k
    return out


def one_split(y, seed, fold):
    """Rows in the order train, validation (a quarter of what is not tested), test; and the two first sizes."""
    outer = folds(y, FOLDS, [seed, 1])
    rest, test = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
    inner = folds(y[rest], 4, [seed, 2, fold])
    train, valid = rest[inner != 0], rest[inner == 0]
    return np.concatenate([train, valid, test]), len(train), len(valid)


def cell(job):
    data, name, seed, arm, family, params = job
    from models import run

    z = np.load(Path(data) / f"{name}.npz")
    X, cat, y, start = z["X"].astype(float), z["cat"], z["y"], time.time()
    rec, parts = dict(dataset=name, seed=seed, arm=arm, n=len(y), events=int((y > 0).sum())), []
    for fold in range(FOLDS):
        ix, ntr, nva = one_split(y, seed, fold)
        try:
            s = run(family, params, X[ix], cat, y[ix], ntr, nva, seed * 10 + fold)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001 - also a panic in Rust: a model that cannot be fitted is scored as the curve without features
            from scoring import evaluate, horizons, kaplan_meier

            yy = y[ix] / np.median(np.abs(y[ix][:ntr]))
            times = horizons(yy[:ntr])
            km = np.tile(kaplan_meier(yy[:ntr + nva], times), (len(yy) - ntr - nva, 1))
            s = dict(evaluate(yy[:ntr], yy[ntr:ntr + nva], yy[ntr + nva:], np.zeros(len(km)), km, km, times), failed=traceback.format_exc()[-700:])
        parts.append(s)
    rec["folds"] = [{k: v if isinstance(v, str) else round(float(v), 7) for k, v in s.items()} for s in parts]
    rec["test"], rec["valid"] = float(np.mean([s["ibs"] for s in parts])), 0.0
    return {**rec, "sec": round(time.time() - start, 1)}


def run_all(data, units, arms, budget, workers=4, parent=None, work=WORK):
    """``units``: (table, repeat). A record that exists in ``parent`` or in an input folder is kept as it is."""
    path, wanted = work / "results.jsonl", {(n, s, a[0]) for n, s in units for a in arms}
    kept = {}
    for old in [Path(p) for p in (parent or [])]:
        for line in old.read_text().splitlines() if old.exists() else []:
            r = json.loads(line)
            if (r["dataset"], r["seed"], r["arm"]) in wanted and "error" not in r:
                kept.setdefault((r["dataset"], r["seed"], r["arm"]), line)
    path.write_text("".join(v + "\n" for v in kept.values()))
    # Units one after the other, so that running out of time leaves whole units behind.
    jobs = [(str(data), n, s, *a) for n, s in units for a in arms if (n, s, a[0]) not in kept][::-1]
    total, start, done, failed, errors, live, lost = len(jobs), time.time(), 0, 0, 0, {}, {}
    ex = ProcessPoolExecutor(workers)
    with path.open("a") as fh:
        while live or (jobs and time.time() - start < budget):
            # A job that was running when a worker died is repeated alone, so that it cannot take others with it.
            while jobs and len(live) < (1 if any(lost.get(j[1:4]) for j in [jobs[-1], *live.values()]) else workers) and time.time() - start < budget:
                job = jobs.pop()
                try:
                    live[ex.submit(cell, job)] = job
                except BrokenProcessPool:  # found broken before anything ran in it
                    jobs.append(job)
                    if not live:
                        ex = ProcessPoolExecutor(workers)
                    break
            if not live:
                continue
            f = next(as_completed(live))
            job = live.pop(f)
            try:
                r = f.result()
            except BrokenProcessPool:  # a worker died: repeat what was running, each job at most twice
                for j in [job, *live.values()]:
                    lost[j[1:4]] = lost.get(j[1:4], 0) + 1
                    if lost[j[1:4]] < 3:
                        jobs.append(j)
                    else:
                        errors += 1
                        fh.write(json.dumps(dict(dataset=j[1], seed=j[2], arm=j[3], error="the worker process died three times")) + "\n")
                live = {}
                ex.shutdown(wait=False)
                ex = ProcessPoolExecutor(workers)
                continue
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            done += 1
            failed += any("failed" in s for s in r["folds"])
            if done % 100 == 0:
                print(f"{time.time() - start:7.0f}s records {done}/{total} failed {failed} errors {errors}", flush=True)
    ex.shutdown()
    summary = dict(records=total, done=done, failed=failed, errors=errors, complete=not jobs and not errors, sec=round(time.time() - start))
    (work / "results.summary.json").write_text(json.dumps(summary))
    print(summary, "kept", len(kept))
