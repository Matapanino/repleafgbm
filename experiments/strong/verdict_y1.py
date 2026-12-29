"""Read y1 by the rules written in LOG.md before launch: ``python3 verdict_y1.py y1a.jsonl y1b.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from arms_y1 import ARMS
from scipy import stats

f, BASE, SPLITS = (lambda v: round(float(100 * np.expm1(v)), 2)), "Y_base", (18, 19, 20)


def line(name, x, drop=False):
    """``x``: log ratios by (table, split). ``drop`` leaves out tables where nothing changed."""
    if drop:
        x = x[x.abs().groupby(level=0).transform("max") > 1e-9]
    v = x.groupby(level=0).mean()
    if len(v) < 3 or not (v != 0).any():
        print(f"  {name:<36} {len(v)} tables", v.map(f).to_dict())
        return dict(n=len(v), mean=0.0, median=0.0, low=0.0, p=1.0, splits=[0.0] * len(SPLITS), v=v, bad={})
    m, h = v.mean(), stats.t.ppf(0.975, len(v) - 1) * stats.sem(v)
    r = dict(n=len(v), mean=m, median=v.median(), low=m - h, p=float(stats.wilcoxon(v).pvalue), splits=x.groupby(level=1).mean().tolist(), v=v,
             bad=v[x.groupby(level=0).min() > np.log(1.02)].map(f).to_dict())
    s = v.sort_values().map(f)
    print(f"  {name:<36} {len(v):>2} tables ({(v.abs() > 1e-9).sum()} changed), mean {f(m):+.2f} [{f(m - h):+.2f}, {f(m + h):+.2f}] median {f(r['median']):+.2f} p {r['p']:.4f} "
          f"better on {(v < 0).sum()} splits {[f(q) for q in r['splits']]}")
    print("      best", s.head(5).to_dict(), "worst", s.tail(5).to_dict())
    return r


def most(r):
    return sum(q < 0 for q in r["splits"]) >= 2


def main():
    here = Path(__file__).parent
    info = pd.DataFrame([r for m in ("open_cat_1222.json", "open_cat_dev2.json") for r in json.loads((here / m).read_text())]).set_index("name")
    d = pd.DataFrame([json.loads(row) for p in sys.argv[1:] for row in open(p)])
    bad = d[d.error.notna()] if "error" in d else d[:0]
    cells = d.groupby(["dataset", "seed"]).arm.nunique()
    want = {(n, s) for n in info.index for s in SPLITS}
    if len(bad) or set(cells.index) != want or cells.min() < len(ARMS):
        sys.exit(f"not read: {len(bad)} failed fits, {len(cells)} of {len(want)} cells")
    d["loss"] = d.test + 0.01 * d.guess
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss"))
    raw = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    at = t.index.get_level_values(0)
    heavy, real, many = at.isin(info.index[info.heavy]), at.isin(info.index[info.levels3 > 0]), at.isin(info.index[info.many > 0])

    print("== Y_many")
    m = line("against the recipe, > 250 levels", (t.Y_many - t[BASE])[many], drop=True)
    keep_many = m["n"] >= 6 and m["mean"] < 0 and m["median"] < 0 and m["p"] < 0.1 and most(m)
    print("  ", "PASS" if keep_many else "fails")
    done = {}
    for arm in ("Y_ts1", "Y_ts2"):
        print(f"== {arm}")
        a, b = line("against Y_many, more than half", (t[arm] - t.Y_many)[heavy]), line("against Y_many, other tables", (t[arm] - t.Y_many)[real & ~heavy])
        whole = line("against the recipe, more than half", (t[arm] - t[BASE])[heavy])
        rest = a["v"].drop("Amazon_employee", errors="ignore").mean()
        harm = b["mean"] > np.log(1.01) or (b["mean"] > np.log(1.003) and b["p"] < 0.1)
        ok = a["mean"] < 0 and a["median"] <= np.log(0.997) and a["p"] < 0.025 and most(a) and rest < 0 and not harm and whole["mean"] < 0
        word = "PASS" if ok else "undecided" if a["low"] < np.log(0.985) and a["mean"] < 0 and not harm else "fails"
        print("  without Amazon_employee: mean", f(rest), "| harm elsewhere:", harm, "| worse by 2% on every split:", {**a["bad"], **b["bad"]}, "|", word,
              "| the hole counts as closed:", bool(ok and whole["mean"] <= np.log(0.98)))
        done[arm] = ok
    print("== the crosses")
    c = line("Y_ts2 against Y_ts1, more than half", (t.Y_ts2 - t.Y_ts1)[heavy])
    pick = "Y_ts2" if done["Y_ts2"] and (not done["Y_ts1"] or (c["mean"] < 0 and c["median"] <= 0)) else "Y_ts1" if done["Y_ts1"] else None
    print("== is cat_many still needed next to the statistics?")
    n = line("Y_ts1 against Y_ts1_alone, > 250", (t.Y_ts1 - t.Y_ts1_alone)[many], drop=True)
    print("TAKEN for categories:", pick, "| cat_many:", bool(keep_many if pick is None else n["mean"] <= 0))
    best = None
    for arm in ("Y_l2", "Y_l2_cap", "Y_l2_four"):
        print(f"== {arm}")
        q = line("against the recipe, classes", (t[arm] - t[BASE])[at.isin(info.index[info.task != "regression"])])
        ok = q["mean"] < 0 and q["median"] <= 0 and q["p"] < 0.05 / 3 and most(q) and not q["bad"]
        print("   car without the floor", [f(v) for v in (raw[arm] - raw[BASE])["car"]], "| worse by 2% on every split:", q["bad"], "|", "PASS" if ok else "fails")
        if ok and (best is None or q["mean"] < best[1]):
            best = arm, q["mean"]
    print("TAKEN for the ridge:", best and best[0])
    print("== only to explain: what CatBoost (defaults, not tuned) loses without its parts, and where we stand against those defaults")
    line("no crosses, more than half", (t.C_nocross - t.C_all)[heavy])
    line("one-hot for statistics, more than half", (t.C_onehot - t.C_nocross)[heavy])
    line("one-hot for statistics, others", (t.C_onehot - t.C_nocross)[real & ~heavy])
    for arm in (BASE, "Y_ts1", "Y_ts2"):
        line(f"{arm} against C_all, more than half", (t[arm] - t.C_all)[heavy])


if __name__ == "__main__":
    main()
