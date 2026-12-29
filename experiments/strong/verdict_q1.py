"""Read q1 and q2 by the rules written in LOG.md before launch: which guard on categories should the library have? ``python3 verdict_q1.py q1.jsonl q2.jsonl``"""
import json
import sys
from pathlib import Path

import analyze as A
import numpy as np
import pandas as pd
from scipy import stats
from verdict_i1 import with_floor

PAIRS = [("rl_shipped_g10", "rl_shipped"), ("rl_shipped_lgb", "rl_shipped"), ("rl_const_g10", "rl_const"), ("rl_const_lgb", "rl_const"),
         ("rl_shipped_lgb", "rl_shipped_g10"), ("rl_const_lgb", "rl_const_g10"), ("rl_shipped", "lgb_td"), ("rl_const", "lgb_td"), ("rl_const_g10", "lgb_td"), ("rl_const_lgb", "lgb_td")]
f = lambda v: float(100 * np.expm1(v))


def main():
    here = Path(__file__).parent
    meta = {r["name"]: (r, i) for i, m in enumerate(("splits_cat.json", "dev2_cat.json")) for r in json.loads((here / m).read_text())}
    rows = [json.loads(line) for p in sys.argv[1:3] for line in open(p)]
    bad = [(r["dataset"], r["arm"], str(r["error"])[:120]) for r in rows if r.get("error")]
    print("cells", len({(r["dataset"], r["seed"]) for r in rows}), "of 80, errors", len(bad), bad[:5])
    d = A.load(sys.argv[1:3])
    d = with_floor(pd.concat([d, d[d.arm == "rl_shipped"].assign(arm="S_full_node")]), {k: r.get("classes") or 0 for k, (r, _) in meta.items()})
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    good = {}
    for a, b in PAIRS:
        v = (t[a] - t[b]).dropna().groupby(level=0).mean()
        first, big = np.array([meta[k][1] == 0 for k in v.index]), np.array([meta[k][0]["n"] >= 8000 for k in v.index])
        p = stats.wilcoxon(v).pvalue if (v != 0).any() else 1.0
        good[a, b] = p < 0.025 and v.median() < 0 and v[first].mean() < 0 and v[~first].mean() < 0 and f(v[big].mean()) <= 0.5
        print(f"{'PASS' if good[a, b] else 'no':<5}{a + ' against ' + b:<34}mean {f(v.mean()):+6.2f} (first set {f(v[first].mean()):+.2f}, second {f(v[~first].mean()):+.2f}; small {f(v[~big].mean()):+.2f}, large {f(v[big].mean()):+.2f}) "
              f"median {f(v.median()):+.2f} p {p:.4f} better on {(v < 0).mean():.0%}, equal on {(v == 0).mean():.0%} of {len(v)}; worst {[(k, round(f(x), 1)) for k, x in v.nlargest(3).items()]}")
    g, l = good["rl_shipped_g10", "rl_shipped"], good["rl_shipped_lgb", "rl_shipped"]
    print("verdict:", "fix the errors first" if bad else "LightGBM's rule" if l and (not g or good["rl_shipped_lgb", "rl_shipped_g10"]) else "a guard of 10 rows" if g else "the guard stays")


if __name__ == "__main__":
    main()
