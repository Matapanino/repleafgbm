"""Read the c1 screen by the rules written in LOG.md before launch."""
import argparse

import analyze as A
import numpy as np
from arms_c1 import ARMS, LEAF_ARMS, SYM_ARMS

SUGGESTED = ["vehicle", "Moneyball"]  # the tables the linear rounds were invented for
# What each arm has to beat; everything else in a family has to beat its base.
REFS = {"S": ["sym"], "S_d8_prune": ["S_d8", "S"], "L_deep_prune": ["L_deep", "L"], "L_evid05": ["L_deep", "L"], "L_evid1": ["L_deep", "L"],
        "small": ["L"], "small_rand": ["small"], "mix_even": ["S", "L"], "mix_credit": ["S", "L"],
        **{f"team_{h}": ["S", "S_bag3", "cats_mean", "cats_race"] for h in ("race", "mean", "weights")}}
for _base, _arms in (("S", SYM_ARMS), ("L", LEAF_ARMS)):
    REFS |= {k: [_base] for k in _arms if k not in REFS and k not in ("sym", _base)}


def compare(df, arm, ref, keep=None):
    """Log loss ratio per table, seeds averaged; returns the numbers a rule may use."""
    w = df[df.arm.isin([arm, ref])].pivot_table(index=["dataset", "seed"], columns="arm", values="test").dropna().clip(lower=1e-9)
    x = np.log(w[arm] / w[ref])
    if keep is not None:
        x = x[x.index.get_level_values(0).isin(keep)]
    t = x.groupby(level=0).mean()
    v = t.to_numpy()
    boot = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].mean(1)
    pct = lambda a: 100 * (np.exp(a) - 1)
    return dict(n=len(v), mean=pct(v.mean()), lo=pct(np.percentile(boot, 5)), hi=pct(np.percentile(boot, 95)), win=float((v < 0).mean()),
                seeds=[round(pct(s.mean()), 2) for _, s in x.groupby(level=1)], worst=pct(v.max()), by_seed=x)


def passes(r):
    return r["hi"] < 0 and r["win"] > 0.5 and len(r["seeds"]) > 1 and max(r["seeds"]) < 0


def judge(df, arm, missing=()):
    """(passed, comparisons) for one arm under its own rule."""
    rows = {ref: compare(df, arm, ref, missing if arm.endswith("_nan") else None) for ref in REFS[arm]}
    ok = all(passes(r) for r in rows.values())
    first = rows[REFS[arm][0]]
    if arm.endswith(("_mid", "_rand")):
        soil = first["by_seed"].get("visualizing_soil")
        ok &= soil is not None and bool((soil < np.log(0.9)).all())
    if arm.endswith(("_back", "_every")):
        names = set(first["by_seed"].index.get_level_values(0)) - set(SUGGESTED)
        rows["without " + "+".join(SUGGESTED)] = r = compare(df, arm, REFS[arm][0], names)
        ok &= passes(r) and first["worst"] <= 5
    return ok, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--missing", nargs="*", default=[], help="tables with missing values, for the _nan arms")
    a = ap.parse_args()
    df = A.load(a.paths)
    print("tables", df.dataset.nunique(), "cells", df.groupby(["dataset", "seed"]).ngroups)
    line = lambda ref, r: f"    vs {ref:<26}{r['mean']:+7.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] better on {r['win']:.0%} of {r['n']}, seeds {r['seeds']}, worst table {r['worst']:+.1f}"
    for arm in REFS:
        ok, rows = judge(df, arm, a.missing)
        print(f"{'PASS' if ok else '  no'} {arm}", *[line(k, r) for k, r in rows.items()], sep="\n")
    print("distance to the CatBoost chosen on validation (all tables, best arm first)")
    dist = {arm: compare(df, arm, "cats_race") for arm, *_ in ARMS if arm not in ("cats_race",)}
    for arm, r in sorted(dist.items(), key=lambda kv: kv[1]["mean"]):
        print(f"  {arm:<14}" + line("cats_race", r).strip())


if __name__ == "__main__":
    main()
