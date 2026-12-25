"""Read y1 by the rules written in LOG.md before launch: ``python3 verdict_y1.py y1a.jsonl y1b.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

f, BASE, SPLITS = (lambda v: round(float(100 * np.expm1(v)), 2)), "Y_base", (18, 19)
ARMS = ("Y_many", "Y_ts1", "Y_ts2", "Y_l2", "C_all", "C_nocross", "C_onehot")


def line(name, x):
    """``x``: log ratios by (table, split); tables where nothing changed say nothing."""
    x = x[x.abs().groupby(level=0).transform("max") > 1e-9]
    v = x.groupby(level=0).mean()
    if len(v) < 3:
        print(f"  {name:<34} {len(v)} tables changed", v.map(f).to_dict())
        return dict(n=len(v), mean=0.0, median=0.0, p=1.0, splits=[0.0, 0.0], v=v, bad={})
    m, h = v.mean(), stats.t.ppf(0.975, len(v) - 1) * stats.sem(v)
    r = dict(n=len(v), mean=m, median=v.median(), p=float(stats.wilcoxon(v).pvalue), splits=x.groupby(level=1).mean().tolist(), v=v,
             bad=v[(x.groupby(level=0).min() > 0) & (v > np.log(1.02))].map(f).to_dict())
    s = v.sort_values().map(f)
    print(f"  {name:<34} {len(v):>2} tables, mean {f(m):+.2f} [{f(m - h):+.2f}, {f(m + h):+.2f}] median {f(r['median']):+.2f} p {r['p']:.4f} better on {(v < 0).sum()} splits {[f(q) for q in r['splits']]}")
    print("      best", s.head(5).to_dict(), "worst", s.tail(5).to_dict())
    return r


def main():
    here = Path(__file__).parent
    info = pd.DataFrame([r for m in ("open_cat_1222.json", "open_cat_dev2.json") for r in json.loads((here / m).read_text())]).set_index("name")
    d = pd.DataFrame([json.loads(row) for p in sys.argv[1:] for row in open(p)])
    bad = d[d.error.notna()] if "error" in d else d[:0]
    cells = d.groupby(["dataset", "seed"]).arm.nunique()
    want = {(n, s) for n in info.index for s in SPLITS}
    if len(bad) or set(cells.index) != want or cells.min() < 1 + len(ARMS):
        sys.exit(f"not read: {len(bad)} failed fits, {len(cells)} of {len(want)} cells")
    d["loss"] = d.test + 0.01 * d.guess
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss"))
    raw = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    at = t.index.get_level_values(0)
    heavy, real = at.isin(info.index[info.heavy]), at.isin(info.index[info.levels3 > 0])
    done = {}
    for arm in ("Y_ts1", "Y_ts2"):
        x = t[arm] - t[BASE]
        print(f"== {arm}")
        a, b = line("more than half categories", x[heavy]), line("other tables with categories", x[real & ~heavy])
        rest = a["v"].drop("Amazon_employee", errors="ignore")
        ok = a["mean"] < 0 and a["median"] <= np.log(0.997) and a["p"] < 0.025 and max(a["splits"]) < 0 and rest.mean() < 0 and b["mean"] <= np.log(1.003)
        print("  without Amazon_employee: mean", f(rest.mean()), "| worse by 2% on both splits:", {**a["bad"], **b["bad"]}, "|", "PASS" if ok else "fails")
        done[arm] = ok
    print("== the crosses, Y_ts2 against Y_ts1")
    c = line("more than half categories", (t.Y_ts2 - t.Y_ts1)[heavy])
    pick = "Y_ts2" if done["Y_ts2"] and (not done["Y_ts1"] or (c["mean"] < 0 and c["median"] <= 0)) else "Y_ts1" if done["Y_ts1"] else None
    print("== Y_many")
    m = line("tables with more than 250 levels", (t.Y_many - t[BASE])[at.isin(info.index[info.many > 0])])
    print("  ", "PASS" if m["n"] >= 6 and m["mean"] < 0 and m["median"] < 0 and (m["v"] < 0).mean() >= 0.6 and max(m["splits"]) < 0 else "fails")
    print("== Y_l2")
    q = line("tables with classes", (t.Y_l2 - t[BASE])[at.isin(info.index[info.task != "regression"])])
    car = [f(v) for v in (raw.Y_l2 - raw[BASE])["car"]]
    print("   car without the floor", car, "|", "PASS" if q["mean"] < 0 and q["median"] <= 0 and q["p"] < 0.05 and max(q["splits"]) < 0 and not q["bad"] else "fails")
    print("TAKEN for categories:", pick)
    print("== only to explain: what CatBoost loses without its parts, and where we stand against its defaults")
    line("no crosses, more than half", (t.C_nocross - t.C_all)[heavy])
    line("one-hot to 255, more than half", (t.C_onehot - t.C_all)[heavy])
    line("one-hot to 255, others", (t.C_onehot - t.C_all)[real & ~heavy])
    for arm in (BASE, "Y_ts1", "Y_ts2"):
        line(f"{arm} against C_all, more than half", (t[arm] - t.C_all)[heavy])


if __name__ == "__main__":
    main()
