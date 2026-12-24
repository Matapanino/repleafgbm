"""Read k1 by the rules written in LOG.md before launch: ``python3 verdict_k1.py f2.jsonl k1.jsonl``.

Every switch against ``K_base`` on the tables it can touch, with the floor of ``verdict_i1``. A correction stays unless it
does harm; an idea must win.
"""
import argparse
import json
from pathlib import Path

import analyze as A
import numpy as np
from arms_k1 import FIXES, IDEAS
from verdict_i1 import show, summary, with_floor

BASE = "K_base"


def wins(r):
    return len(r["seeds"]) > 1 and max(r["seeds"]) < 0 and r["hi"] < 0 and r["win"] > 0.5


def harms(r):
    return r["lo"] > 0 or (r["mean"] > 0.5 and min(r["seeds"]) > 0)


def read(df, arm):
    """(comparison on the touched tables, comparison on all tables)"""
    t = np.log(df.pivot_table(index=["dataset", "seed"], columns="arm", values="test").clip(lower=1e-9))
    same = df[(df.arm == arm) & (df["copied"] == True)]  # noqa: E712  (absent in older records)
    x = (t[arm] - t[BASE]).dropna()
    return summary(x[~x.index.isin(list(zip(same.dataset, same.seed)))]), summary(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="f2 (for the floor and the check of the base) and k1")
    info = {r["name"]: r.get("classes") or 0 for r in json.loads((Path(__file__).parent / "splits.json").read_text())}
    raw = A.load(ap.parse_args().paths)
    w = raw.pivot_table(index=["dataset", "seed"], columns="arm", values="test")[["S_fn_cat", BASE]].dropna()
    print("base equals S_fn_cat of f2 in", int((w.S_fn_cat == w[BASE]).sum()), "of", len(w), "cells; largest difference", f"{100 * (w[BASE] / w.S_fn_cat - 1).abs().max():.3g}%")
    df = with_floor(raw, info)
    group = {t: df.task == t for t in ("regression", "binary", "multiclass")}
    for name in [*FIXES, *IDEAS, "fixes", "fixes_charge"]:
        arm = f"K_{name}"
        if (df[df.arm == arm]["copied"] == True).all():  # noqa: E712
            print("      no table touched by", name)
            continue
        r, everywhere = read(df, arm)
        rule = ("DROP " if harms(r) else "stays") if name in FIXES or name == "fixes" else ("PASS " if wins(r) else "no   ")
        print(f"{rule} {name:<14} all tables {everywhere['mean']:+.2f} [{everywhere['lo']:+.2f}, {everywhere['hi']:+.2f}]")
        show("  touched tables", r)
        for t, k in group.items():
            q = read(df[k], arm)[0] if not (df[k & (df.arm == arm)]["copied"] == True).all() else None  # noqa: E712
            if q and q["n"] < r["n"]:
                show(f"    {t}", q)


if __name__ == "__main__":
    main()
