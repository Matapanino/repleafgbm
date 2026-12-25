"""Read sv1 by the rules in LOG.md: python verdict_sv1.py results.jsonl [base]"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RIVALS = ("ridge", "xgb_cox", "xgb_aft", "cat_cox", "sk_boost", "sk_forest")


def load(paths):
    rows = [json.loads(line) for p in paths for line in open(p)]
    assert not any("error" in r for r in rows), [r for r in rows if "error" in r][:3]
    flat = [dict(table=r["dataset"], seed=r["seed"], arm=r["arm"], events=r["events"], fold=i, failed="failed" in f, **{k: v for k, v in f.items() if k != "failed"})
            for r in rows for i, f in enumerate(r["folds"])]
    d = pd.DataFrame(flat)
    count = d.groupby(["table", "arm"]).size().unstack()
    assert count.notna().all().all() and (count.nunique(axis=1) == 1).all(), "some arm misses folds"
    return d


def compare(d, base):
    """One row per arm and table: the differences to the base."""
    m = d.groupby(["arm", "table"])[["ibs", "c", "nll", "uno"]].mean().unstack(0)
    out = []
    for arm in m["c"].columns.drop(base):
        out.append(pd.DataFrame(dict(arm=arm, dI=100 * np.log(m["ibs"][arm] / m["ibs"][base]), dC=100 * (m["c"][arm] - m["c"][base]),
                                     dN=100 * (m["nll"][arm] - m["nll"][base]), dU=100 * (m["uno"][arm] - m["uno"][base]))))
    return pd.concat(out).set_index("arm", append=True).swaplevel()


def p_value(x):
    x = x[x != 0]
    return wilcoxon(x).pvalue if len(x) > 5 else 1.0


def summary(x):
    r = np.random.default_rng(0)
    out = {}
    for arm, g in x.groupby(level=0):
        ci = np.percentile(g.dI.to_numpy()[r.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5])
        out[arm] = dict(dI=g.dI.mean(), lo=ci[0], hi=ci[1], median=g.dI.median(), better=(g.dI < 0).mean(), pI=p_value(g.dI),
                        dC=g.dC.mean(), betterC=(g.dC > 0).mean(), pC=p_value(g.dC), dN=g.dN.mean(), dU=g.dU.mean())
    return pd.DataFrame(out).T


def passes(s, level):
    return (s.dI < 0) & (s.dC > 0) & ((s.pI < level) | (s.pC < level))


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    base = sys.argv[2] if len(sys.argv) > 2 else "log"
    d = load(sys.argv[1:2])
    print("failed fits by arm:", d.groupby("arm").failed.sum().loc[lambda v: v > 0].to_dict(), "of", int(d.groupby("arm").size().iloc[0]))
    x = compare(d, base)
    events = d.groupby("table").events.first()
    small = x[x.index.get_level_values(1).map(events) < 500]
    for name, part, level in (("all tables", x, 0.05), ("under 500 events", small, 0.01), ("500 events or more", x.drop(small.index), 0.01)):
        s = summary(part)
        s["goes on"] = passes(s, level)
        print(f"\n{name}: {part.index.get_level_values(1).nunique()} tables, against {base}")
        print(s.sort_values("dI").round(dict(dI=2, lo=2, hi=2, median=2, better=2, pI=4, dC=2, betterC=2, pC=4, dN=2, dU=2)).to_string())
    own = [a for a in d.arm.unique() if a not in RIVALS]
    k = d[d.arm == base].groupby("table")[["ibs", "ibs_km", "c"]].mean()
    print("\nskill of the base over the curve without features, percent:", (100 * (1 - k.ibs / k.ibs_km)).round(1).to_dict())
    print("own arms", len(own))
