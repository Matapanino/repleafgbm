"""Read the f1 (confirmation, seeds 3 and 4) run by the rules written in LOG.md before launch."""
import argparse

import analyze as A
import numpy as np
from verdict_c1 import compare
from verdict_e2 import passes

OURS, CATS = ["S", "L", "S_lr025", "L_lr025"], ["cat_default", "cat_td", "cat_default_lr025", "cat_td_lr025"]
PICKS = {"pick_auto": ["S", "S_auto"], "pick_D4": ["S", "D4"], "pick_C": ["S", "C"], "pick_C_auto": ["S", "C_auto"], "ours4": OURS, "cats4": CATS}
RULES = [("rate, S", "S_lr025", ["S"]), ("rate, L", "L_lr025", ["L"]), ("bending as an option", "pick_auto", ["S", "pick_D4"]), ("bending, leaf-wise", "C_auto", ["C"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    df = A.load([ap.parse_args().path])
    assert set(df.seed) <= {3, 4}, "new splits only"
    for name, members in PICKS.items():
        df = A.race(df, name, members)

    def show(arm, ref, keep=None, note=""):
        r = compare(df, arm, ref, keep)
        q = 100 * r["by_seed"].groupby(level=0).mean()
        print(f"    {arm:<12} vs {ref:<18}{r['mean']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] moved {(q < -0.5).sum()} down {(q > 0.5).sum()} up of {r['n']}, seeds {[float(s) for s in r['seeds']]}, worst {r['worst']:+.1f} {note}")
        return r["mean"]

    print("tables", df.dataset.nunique(), "cells", df[df.arm == "S"].groupby(["dataset", "seed"]).ngroups)
    for name, arm, refs in RULES:
        ok = passes(df, arm, refs[0]) and all(compare(df, arm, ref)["mean"] < 0 for ref in refs[1:])
        print("PASS" if ok else "  no", name)
        for ref in refs:
            show(arm, ref)
    print("controls, for reading only")
    for arm, ref in (("pick_D4", "S"), ("pick_C", "S"), ("pick_C_auto", "S"), ("cat_default_lr025", "cat_default"), ("cat_td_lr025", "cat_td")):
        show(arm, ref)
    print("distance to CatBoost, four settings each, chosen on validation; dev tables, so no final verdict")
    groups = {t: set(df.dataset[df.task == t]) for t in ("regression", "binary", "multiclass")}
    show("ours4", "cats4")
    for t, keep in groups.items():
        if keep:
            show("ours4", "cats4", keep, t)
    for ref in ("lgb_td", "xgb_td"):
        show("ours4", ref)


if __name__ == "__main__":
    main()
