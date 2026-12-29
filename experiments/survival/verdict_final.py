"""Read the frozen comparison once: python verdict_final.py results.jsonl"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from arms_final import ARMS
from bench import FOLDS
from pack import repeats
from scipy.stats import wilcoxon
from verdict_sv1 import compare
from verdict_sv3 import interval

TABLES = "carpenterfdadata cost tumor std trace peakvo2 cat_adoption flchain nafld1 child".split()
RIVALS = ["cat_tuned", "xgb_tuned", "aft_tuned", "sk_boost", "sk_forest"]
LIBRARY = ["lib_folds", "lib_time", "lib_one"]
LEVEL = 0.025


def load(paths):
    """Check the entire grid before flattening it. Never deduplicate a restart silently."""
    sizes, seen, rows = {}, set(), []
    required = {"dataset", "seed", "arm", "n", "events", "folds", "sec"}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if "error" in r or not required <= r.keys():
                raise ValueError("incomplete or errored record")
            name, seed, arm = key = r["dataset"], r["seed"], r["arm"]
            size = r["n"], r["events"]
            if not all(type(v) is int for v in (*size, seed)) or not 0 < size[1] <= size[0]:
                raise ValueError(f"invalid row, event or repeat count: {key}")
            if name not in TABLES or key in seen or sizes.setdefault(name, size) != size:
                raise ValueError(f"unexpected, duplicate or inconsistent record: {key}")
            folds = r["folds"]
            if not isinstance(folds, list) or len(folds) != FOLDS:
                raise ValueError(f"incomplete folds: {key}")
            seen.add(key)
            for f in folds:
                if not isinstance(f, dict):
                    raise ValueError(f"invalid fold: {key}")
                rows.append(dict(f, table=name, arm=arm, failed="failed" in f, sec=r["sec"]))
    expected = {(t, k, a) for t, (_, e) in sizes.items()
                for k in range(repeats(e)) for a, *_ in ARMS}
    if set(sizes) != set(TABLES) or seen != expected:
        raise ValueError("expected all ten tables, every repeat from zero and all final arms")
    lib = [r for r in rows if r["arm"] in LIBRARY]
    failed = sum(r["failed"] for r in lib)
    counts = Counter(r["arm"] for r in rows if r["failed"])
    print(f"Failed fits: library {failed}/{len(lib)}, all {sum(counts.values())}/{len(rows)}",
          dict(counts))
    if 100 * failed > len(lib):
        raise SystemExit("More than 1% of library fits failed. Investigate before reading scores.")
    d = pd.DataFrame(rows)
    fields = ["ibs", "ibs_km", "c", "nll", "uno", "sec"]
    if not np.isfinite(d.reindex(columns=fields)).all().all():
        raise ValueError("missing or non-finite fold scores or timing")
    if (d.ibs <= 0).any() or (d.sec < 0).any() or not d.c.between(0, 1).all():
        raise ValueError("missing or invalid fold scores or timing")
    return d


def holm(p):
    """Step down in ascending p order, then restore rival order."""
    ordered = p.sort_values()
    return (ordered * np.arange(len(p), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def p_less(x):
    x = x[x != 0]
    return wilcoxon(x, alternative="less").pvalue if len(x) else 1.0


def read(d):
    rows = {}
    for base, *_ in ARMS:
        if base == "lib_folds":
            continue
        x = compare(d[d.arm.isin(["lib_folds", base])], base)
        i, c = x.dI, x.dC
        lo, hi = interval(i)
        lc, hc = interval(c)
        rows[base] = dict(
            dI=i.mean(), lo=lo, hi=hi, median=i.median(), better=(i < 0).sum(),
            pI=p_less(i), pIworse=p_less(-i),
            dC=c.mean(), loC=lc, hiC=hc, medianC=c.median(), betterC=(c > 0).sum(),
            pC=p_less(-c), pCworse=p_less(c))
    t = pd.DataFrame.from_dict(rows, orient="index")
    for score in ("I", "C"):
        t.loc[RIVALS, "holm" + score] = holm(t.loc[RIVALS, "p" + score])
    pi, pc = t.holmI.fillna(t.pI), t.holmC.fillna(t.pC)
    t["beats"] = ((pi < LEVEL) & (t.pCworse >= LEVEL)) | ((pc < LEVEL) & (t.pIworse >= LEVEL))
    t["worse"] = ((t.pIworse < LEVEL) & (t.pC >= LEVEL)) | ((t.pCworse < LEVEL) & (t.pI >= LEVEL))
    t.loc["lib_time", ["beats", "worse"]] = False  # descriptive only
    return t


def decide(t):
    wins = [a for a in RIVALS if t.beats[a]]
    losses = [a for a in RIVALS if t.worse[a]]
    if wins == RIVALS:
        out = ["1: lower error than tuned CatBoost, XGBoost and scikit-survival "
               "on ten tables that were not used for development."]
    elif losses:
        out = [f"2: worse than {', '.join(losses)}. The estimator stays experimental. "
               "Look for the reason on the development tables."]
    else:
        out = ["3: no clear difference on ten tables to " + ", ".join(a for a in RIVALS if a not in wins) + " (give the intervals)."]
        if wins:
            out[0] += " Better than " + ", ".join(wins) + "."
    for name in ("cat", "xgb"):
        if t.beats[name + "_tuned"] and not t.beats[name + "_folds"]:
            out.append(f"4: {name}_folds is not behind lib_folds while {name}_tuned is. "
                       "The averaging may be the reason for the gain.")
    if t.beats.lib_one:
        out.append("5: the guide's first example uses n_folds=4. "
                   "It stays optional because it needs early stopping and four times the work.")
    if not t.beats.ridge_all:
        out.append("6: first compare with the linear model (n_estimators=0).")
    return [*out, "7: lib_time is reported, not judged."]


def settings(d):
    for name, family, p in ARMS:
        if family not in ("pick", "rotate"):
            continue
        keys = ["picked"] if family == "pick" else [f"picked_{k}" for k in range(4)]
        grid = (p if family == "pick" else p["member"][1])["among"]
        fits = d.loc[(d.arm == name) & ~d.failed]
        counts = Counter(fits.reindex(columns=keys).to_numpy().ravel())
        if any(k not in range(len(grid)) for k in counts):
            raise ValueError(f"missing or invalid picked setting for {name}")
        for k in sorted(counts):
            yield f"{name} {counts[k]} x {grid[int(k)]}"


def main(paths):
    d = load(paths)
    picked = list(settings(d))
    t = read(d)
    print("lib_folds vs each row. Lower dI and higher dC favor lib_folds. "
          "95% bootstrap intervals, wins out of ten.")
    print(t.drop(columns=["beats", "worse"]).round(5).to_string(na_rep="-"))
    seconds = d.groupby("arm").sec.mean() / FOLDS
    print("Seconds per outer fit including tuning\n" + seconds.round(2).to_string())
    print("Settings picked", *picked, *decide(t), sep="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
