"""Summarise paired results: every arm against a reference, by task, plus mean ranks.

Relative loss is test/test_ref; the summary is the geometric mean over tables
(seeds averaged first), so one table is one vote. "race(a,b)" picks per cell
the arm with the lower validation loss and costs no extra fits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RIVALS = ["lgb_default", "xgb_default", "cat_default", "lgb_td", "xgb_td", "cat_td"]


def load(paths):
    rows = [json.loads(x) for p in paths for x in Path(p).read_text().splitlines()]
    df = pd.DataFrame(rows)
    if "error" in df:
        bad = df[df["error"].notna()]
        if len(bad):
            print("ERRORS", len(bad), bad[["dataset", "arm"]].drop_duplicates().head(8).values.tolist())
        df = df[df["error"].isna()]
    return df.drop_duplicates(["dataset", "seed", "arm"])


def collapse_trials(df):
    """Replace search trials ``name#k`` by the trial with the lowest validation loss per cell."""
    for name in sorted({a.split("#")[0] for a in df.arm if "#" in a}):
        arms = [a for a in df.arm.unique() if a.split("#")[0] == name and "#" in a]
        df = race(df, name, arms)
        df = df[~df.arm.isin(arms)]
    return df


def race(df, name, arms):
    sub = df[df.arm.isin(arms)]
    full = sub.groupby(["dataset", "seed"]).arm.transform("nunique") == len(arms)
    pick = sub[full].sort_values("valid").groupby(["dataset", "seed"], as_index=False).first()
    return pd.concat([df, pick.assign(arm=name)], ignore_index=True)


def table(df, ref, tasks=("regression", "binary", "multiclass")):
    """Mean log ratio per arm and task with a table-level bootstrap interval."""
    w = df.pivot_table(index=["task", "dataset", "seed"], columns="arm", values="test").dropna()
    w = w.clip(lower=1e-9)
    lr = np.log(w.div(w[ref], axis=0)).groupby(level=["task", "dataset"]).mean()
    rng = np.random.default_rng(0)
    out = {}
    for t in ("all", *tasks):
        x = lr if t == "all" else lr[lr.index.get_level_values(0) == t]
        if not len(x):
            continue
        v = x.to_numpy()
        boot = np.stack([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(1000)])
        lo, hi = np.percentile(boot, [5, 95], axis=0)
        out[t, "n"] = pd.Series(len(v), index=x.columns)
        out[t, "%"] = pd.Series(100 * (np.exp(v.mean(0)) - 1), index=x.columns)
        out[t, "med%"] = pd.Series(100 * (np.exp(np.median(v, 0)) - 1), index=x.columns)
        out[t, "win"] = pd.Series((v < 0).mean(0), index=x.columns)
        if t == "all":
            out[t, "lo"], out[t, "hi"] = pd.Series(100 * (np.exp(lo) - 1), index=x.columns), pd.Series(100 * (np.exp(hi) - 1), index=x.columns)
    return pd.DataFrame(out).sort_values(("all", "%"))


def ranks(df, arms):
    w = df[df.arm.isin(arms)].pivot_table(index=["task", "dataset"], columns="arm", values="test").dropna()
    r = w.rank(axis=1)
    out = r.groupby(level="task").mean()
    out.loc["all"] = r.mean()
    return out.T.sort_values("all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ref", default="cat_default")
    ap.add_argument("--race", action="append", default=[], help="name=arm1,arm2")
    ap.add_argument("--only", nargs="*", default=[], help="keep these arms and the reference")
    ap.add_argument("--rank", nargs="*", default=[], help="own arms ranked against the rivals, one table each")
    a = ap.parse_args()
    df = load(a.paths)
    for r in a.race:
        name, arms = r.split("=")
        df = race(df, name, arms.split(","))
    df = collapse_trials(df)
    if a.only:
        df = df[df.arm.isin([*a.only, a.ref])]
    cells = df.groupby(["dataset", "seed"]).ngroups
    print("tables", df.dataset.nunique(), "cells", cells, "arms", df.arm.nunique())
    with pd.option_context("display.width", 220, "display.max_columns", 40, "display.max_rows", 200, "display.float_format", "{:.2f}".format):
        print(table(df, a.ref).to_string())
        for arm in a.rank:
            print(ranks(df, [*RIVALS, arm]).to_string())
        print(df.groupby("arm").agg(sec=("sec", "mean"), rounds=("rounds", "mean")).sort_values("sec").T.round(1).to_string())


if __name__ == "__main__":
    main()
