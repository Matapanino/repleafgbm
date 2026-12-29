"""Read one complete tm1 run, or print a planning estimate with --estimate."""
import argparse
import json
from pathlib import Path

import numpy as np
import time_bench as tm

HERE = Path(__file__).parent
GROUPS = ("binning", "histogram", "split search", "leaves", "pairs", "lines", "prediction", "rest")


def estimate(datasets):
    """Old timings are workload proxies only. Assume no speedup in the four-thread pass."""
    old = {}
    for path in HERE.glob("results_final2_*.jsonl"):
        for r in map(json.loads, path.read_text().splitlines()):
            if r["seed"] == 0:
                old[r["dataset"], r["arm"]] = r["sec"]
    cat = sum(old[n, "C_half_refit"] for n, _ in datasets)
    rep = sum(old[n, "N_full_slow_refit"] for n, _ in datasets)
    jobs = [j for _, seq in tm.schedule(datasets) for j in seq]
    profiles = sum(old[j["dataset"], "N_full_slow_refit"] for j in jobs if not j["repeat"])
    print(f"Old split 0, {len(datasets)} tables, C_half_refit {cat:.2f}s, N_full_slow_refit {rep:.2f}s")
    print("Planning assumptions: same times at both thread counts, R_default and R_full each half R_best,")
    print("C/L/X_default each 1/20 of C_best20, 2x for profiling, 2s per worker for startup and warm-up.")
    costs = {"C_best20": 2 * cat, "R_best": 4 * rep, "R_default + R_full": 8 * rep / 2,
             "C/L/X_default": 12 * cat / 20, "profiles": 2 * profiles, "startup": 2 * len(jobs)}
    total = sum(costs.values())
    for label, seconds in costs.items():
        print(f"{label:20} {seconds/3600:.2f} h")
    print(f"{len(jobs)} processes, {total/3600:.2f} h, C_best20 {costs['C_best20']/total:.1%}, "
          f"{9-total/3600:.2f} h left of 9 h")


def ratio(values):
    """Resample paired table log ratios, never individual fits."""
    logs = np.log(values)
    draws = np.random.default_rng(0).choice(logs, (10000, len(logs)))
    lo, hi = np.exp(np.quantile(draws.mean(axis=1), [0.025, 0.975]))
    return f"{np.exp(logs.mean()):.3f} [{lo:.3f}, {hi:.3f}]"


def report(rows, datasets):
    units, _ = tm.checked(rows, datasets)
    if len(units) != len(datasets) * len(tm.THREADS):
        raise ValueError("incomplete timing or profile data")
    runs, profiles = {}, []
    for seq in units.values():
        for r in seq:
            if not r["repeat"]:
                profiles.append(r)
                continue
            if r["cpu_sec"] > 1.1 * r["threads"] * r["sec"] + 0.1:
                raise ValueError(f"more threads than allowed: {r['dataset']} {r['arm']} {r['cpu_sec']:.1f}s of CPU in {r['sec']:.1f}s on {r['threads']}")
            runs.setdefault((r["dataset"], r["threads"], r["arm"]), []).append(r)
    twice = [sorted(r["sec"] for r in v) for v in runs.values() if len(v) == 2]
    noisy, pairs = sum(b > 1.25 * a for a, b in twice), len(twice)
    # The mean of two runs, not the faster one: C_best20 runs once and has no second chance.
    best = {k: v[0] | dict(sec=sum(r["sec"] for r in v) / len(v), cores=sum(r["cpu_sec"] for r in v) / sum(r["sec"] for r in v)) for k, v in runs.items()}
    if 4 * noisy > pairs:
        raise ValueError(f"machine not quiet: {noisy}/{pairs} pairs differ by more than 25%")
    print(f"{noisy}/{pairs} pairs differ by more than 25%. Geometric mean wall ratios [95% table bootstrap].")
    for threads in tm.THREADS:
        print(f"\n{threads} thread(s)")
        for a, b in [("R_best", "C_best20"), ("R_best", "C_default"), ("R_full", "C_default")]:
            values = [best[n, threads, a]["sec"] / best[n, threads, b]["sec"] for n, _ in datasets]
            print(f"{a} / {b} {ratio(values)}")
        print("dataset arm seconds cores valid test")
        for name, _ in datasets:
            for arm in tm.NAMES:
                r = best[name, threads, arm]
                print(f"{name} {arm} {r['sec']:.3f} {r['cores']:.2f} {r['valid']:.8g} {r['test']:.8g}")
    print("\nR_best one thread, own seconds across all functions")
    for r in profiles:
        print(r["dataset"], " ".join(f"{g}={r['groups'].get(g, 0):.6f}" for g in GROUPS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="?", default=Path("results.jsonl"))
    parser.add_argument("--manifest", type=Path, default=HERE / "time_tables.json")
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    tables = sorted(json.loads(args.manifest.read_text()), key=lambda r: r["n"] * r["d"])
    datasets = [(r["name"], r["task"]) for r in tables]
    if args.estimate:
        estimate(datasets)
        return
    try:
        report(map(json.loads, args.results.read_text().splitlines()), datasets)
    except (ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"tm1 refused: {exc}") from exc


if __name__ == "__main__":
    main()
