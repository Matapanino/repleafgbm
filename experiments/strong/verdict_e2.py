"""Read the e2 (lines inside trees, second design) screen by the rules written in LOG.md before launch."""
import argparse
import json
from pathlib import Path

import analyze as A
from verdict_c1 import compare

# the base first, then the simpler version it must beat to be worth keeping (from e1 or c1 where it was run there)
REFS = {"S_slope": ["S", "S_node"], "S_T": ["S", "S_Troot", "S_line"], "S_Troot": ["S", "S_line"], "S_Troot_slope": ["S", "S_Troot", "S_slope"],
        "S_joint": ["S", "S_full100", "S_line"], "S_joint_slope": ["S", "S_joint", "S_slope"], "S_full100": ["S", "S_full"], "S_full_slope": ["S", "S_slope", "S_full"],
        "S_joint_path": ["S", "S_joint", "S_path"], "S_joint_slope_path": ["S", "S_joint_path", "S_joint_slope"], "L_joint": ["L", "L_line"], "L_T": ["L", "L_line"]}
# named before launch: near-copies or straight columns for the global lines, slopes that depend on another column for the cuts
NAMED = {"copies": ["vehicle", "Moneyball", "qsar_biodeg", "ozone", "nomao", "us_crime"], "slopes": ["kin8nm", "cpu_act", "houses", "SGEMM_GPU", "covertype", "electricity"]}
MOVES = 0.5  # log points: tables that move less say nothing about direction


def passes(df, arm, ref):
    """The rule of LOG.md, with and without the table whose columns hold near-copies of its target."""
    return all(_passes(compare(df, arm, ref, keep)) for keep in (None, set(df.dataset) - {"SGEMM_GPU"}))


def _passes(r):
    q = 100 * r["by_seed"].groupby(level=0).mean()
    return r["hi"] < 0 and max(r["seeds"]) < 0 and len(r["seeds"]) > 1 and (q < -MOVES).sum() > (q > MOVES).sum()


SMALL = 5000  # training rows


def line(ref, r):
    return f"    vs {ref:<18}{r['mean']:+7.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] better on {r['win']:.0%} of {r['n']}, seeds {[float(x) for x in r['seeds']]}, worst table {r['worst']:+.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="e2 results; add e1, c1 and b2 results to see the distance to CatBoost")
    df = A.load(ap.parse_args().paths)
    rows = {r["name"]: 0.6 * r["n"] for r in json.loads((Path(__file__).parent / "splits.json").read_text())}
    print("tables", df.dataset.nunique(), "cells", df[df.arm == "S"].groupby(["dataset", "seed"]).ngroups)
    tables = set(df.dataset)
    regression = set(df.dataset[df.task == "regression"])
    small = {t for t in tables if rows.get(t, SMALL) < SMALL}
    for arm, refs in REFS.items():
        r = compare(df, arm, refs[0])
        print(f"{'PASS' if passes(df, arm, refs[0]) else '  no'} {arm}", *(line(ref, compare(df, arm, ref)) for ref in refs if ref in set(df.arm)), sep="\n")
        for name, keep in (("regression", regression), ("classes", tables - regression), ("small", small), ("large", tables - small), *((k, set(v) & tables) for k, v in NAMED.items())):
            if keep:
                print(line(name, compare(df, arm, refs[0], keep)))
    if {"cat_default", "cat_td"} <= set(df.arm):
        df = A.race(df, "cats_race", ["cat_default", "cat_td"])
        for arm in ("S", "L", *REFS):
            print(f"  {arm:<13}", line("cats_race", compare(df, arm, "cats_race")).strip())


if __name__ == "__main__":
    main()
