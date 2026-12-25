"""Read o1 and o2 by the rules written in LOG.md before launch: ``python3 verdict_o1.py o1.jsonl o2.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

f, BASE, CELLS = (lambda v: float(100 * np.expm1(v))), "rl_shipped", 120


def harmless(x, size):
    """``x``: log ratios of one arm to the released settings by (table, split); tables whose predictions did not change at all say nothing."""
    v = x.groupby(level=0).mean()
    v = v[x.abs().groupby(level=0).max() > 1e-6]  # rounding differs between Rust and NumPy
    c, big = v.clip(np.log(0.95), np.log(1.05)), size.reindex(v.index) >= 8000
    up = c.mean() + stats.t.ppf(0.95, len(c) - 1) * stats.sem(c)
    every = (x.groupby(level=0).min() > 0).reindex(v.index)
    bad = v[every & (v > np.log(1.02))]
    ok = up <= np.log(1.005) and (not big.any() or v[big].mean() <= np.log(1.005)) and not len(bad)
    print(f"{'HARMLESS' if ok else 'no':<9} changed {len(v)} of {x.index.get_level_values(0).nunique()} tables | mean {f(v.mean()):+.2f} median {f(v.median()):+.2f} better on {(v < 0).sum()} | "
          f"mean cut at 5% {f(c.mean()):+.2f}, upper bound {f(up):+.2f} | large tables {f(v[big].mean()):+.2f} ({big.sum()}) | signed-rank p {stats.wilcoxon(v).pvalue:.4f}")
    print("          worse by 2% on every split:", bad.map(f).round(1).to_dict(), "| best", v.sort_values().head(5).map(f).round(1).to_dict(), "| worst", v.sort_values().tail(4).map(f).round(1).to_dict())
    return ok, v


def main():
    here = Path(__file__).parent
    info = {r["name"]: r for m in ("splits_cat.json", "dev2_cat.json") for r in json.loads((here / m).read_text())}
    d = pd.DataFrame([json.loads(line) for p in sys.argv[1:] for line in open(p)])
    bad = d[d.error.notna()] if "error" in d else d[:0]
    cells = d.groupby(["dataset", "seed"]).arm.nunique()
    if len(bad) or len(cells) != CELLS or cells.min() < 5:
        sys.exit(f"not read: {len(bad)} failed fits, {len(cells)} of {CELLS} cells")
    d["loss"] = d.test + 0.01 * d.guess
    t, size = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss")), pd.Series({k: r["n"] for k, r in info.items()})
    done = {}
    for arm in ("two_column", "two_node", "two_missing", "two_rest"):
        print(f"== {arm}")
        done[arm] = harmless(t[arm] - t[BASE], size)
    for a, b in (("two_node", "two_column"), ("two_missing", "two_node"), ("two_rest", "two_node")):
        v = (t[a] - t[b]).groupby(level=0).mean()
        v = v[v.abs() > 1e-6]
        print(f"{a} against {b}: {len(v)} tables differ, mean {f(v.mean()):+.2f} median {f(v.median()):+.2f}, p {stats.wilcoxon(v).pvalue if len(v) > 5 else 1:.4f}", v.map(f).round(1).to_dict())
        done[a] = (*done[a], v.mean(), stats.wilcoxon(v).pvalue if len(v) > 5 else 1.0)
    pick = "two_column" if done["two_column"][0] else None
    if done["two_node"][0] and (pick is None or done["two_node"][2] < 0):
        pick = "two_node"
    if pick == "two_node" and done["two_rest"][0] and done["two_rest"][2] < 0 and done["two_rest"][3] < 0.05:
        pick = "two_rest"
    print("PROPOSED:", pick, "| missing values may count as one of the two:", bool(done["two_missing"][0] and (done["two_missing"][2] <= 0 or np.isnan(done["two_missing"][2]))))


if __name__ == "__main__":
    main()
