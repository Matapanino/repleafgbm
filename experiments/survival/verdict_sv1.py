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
    d = pd.DataFrame(flat).drop_duplicates(["table", "seed", "arm", "fold"])  # sv1 and sv2 share some arms
    count = d.groupby(["table", "arm"]).size().unstack()
    assert count.notna().all().all() and (count.nunique(axis=1) == 1).all(), "some arm misses folds"
    return d


def compare(d, base):
    """One row per arm and table: the differences to the base. ``dS``: points of skill, the share of the featureless curve's Brier score that is saved."""
    m = d.groupby(["arm", "table"])[["ibs", "c", "nll", "uno"]].mean().unstack(0)
    km = d.groupby("table").ibs_km.mean()
    out = []
    for arm in m["c"].columns.drop(base):
        out.append(pd.DataFrame(dict(arm=arm, dI=100 * np.log(m["ibs"][arm] / m["ibs"][base]), dC=100 * (m["c"][arm] - m["c"][base]),
                                     dN=100 * (m["nll"][arm] - m["nll"][base]), dU=100 * (m["uno"][arm] - m["uno"][base]), dS=100 * (m["ibs"][base] - m["ibs"][arm]) / km)))
    return pd.concat(out).set_index("arm", append=True).swaplevel()


def p_better(x):
    """One-sided signed-rank test that ``x`` (negative = better) lies below zero."""
    x = x[x != 0]
    return wilcoxon(x, alternative="less").pvalue if len(x) > 5 else 0.5


def summary(x):
    r = np.random.default_rng(0)
    out = {}
    for arm, g in x.groupby(level=0):
        ci = np.percentile(g.dI.to_numpy()[r.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5])
        out[arm] = dict(dI=g.dI.mean(), lo=ci[0], hi=ci[1], median=g.dI.median(), better=(g.dI < 0).mean(), pI=p_better(g.dI), pIworse=p_better(-g.dI),
                        dC=g.dC.mean(), betterC=(g.dC > 0).mean(), pC=p_better(-g.dC), pCworse=p_better(g.dC), dN=g.dN.mean(), dU=g.dU.mean(), dS=g.dS.mean())
    return pd.DataFrame(out).T


def passes(s, level):
    return ((s.pI < level) & (s.pCworse >= 0.025)) | ((s.pC < level) & (s.pIworse >= 0.025))


SECOND = dict(start=["ridge"], blend=["ridge"], start_rotate=["start", "same_five", "ridge_rotate"], ridge_rotate=["ridge"], other_five=["start", "same_five"], start_seen=["start"], start_frailty=["start"], hazard_start=["start", "hazard"], linear_leaf=["mm"], events5=["rows5"], hazard=["hazard1"],
              start_placebo=["start"], start_own_shape=["start", "own_shape"], start_two_heads=["start"], start_timed=["start", "timed"], start_pull100=["start", "pull100"],
              start_slope=["start", "start_seen"], own_shape_both=["own_shape"], pull30=["start"], pull100=["start"], pull300=["start"], theories=["start", "same_five", "other_five"], same_five=["start"])
DIGITS = dict(dI=2, lo=2, hi=2, median=2, better=2, pI=4, pIworse=4, dC=2, betterC=2, pC=4, pCworse=4, dN=2, dU=2, dS=2)


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    d = load(sys.argv[1:])
    base = "log"
    f = d[d.failed].groupby(["arm", "table"]).size()
    print("failed fits:", {f"{a} on {t}": int(n) for (a, t), n in f.items()}, "of", len(d))
    x = compare(d, base)
    events = d.groupby("table").events.first()
    small = x[x.index.get_level_values(1).map(events) < 500]
    if "placebo" in set(x.index.get_level_values(0)) and passes(summary(x.loc[["placebo"]]), 0.025).iloc[0]:
        print("placebo passed: every idea has to beat it too")
        SECOND.update({a: [*SECOND.get(a, []), "placebo"] for a in set(d.arm) - {base, "placebo", *RIVALS}})
    for name, part, level in (("all tables", x, 0.025), ("under 500 events", small, 0.005), ("500 events or more", x.drop(small.index), 0.005)):
        s = summary(part)
        s["seen"] = (s.dC >= 1) | (s.dS >= 2)  # large enough for a reader of the curves to notice
        s["goes on"] = passes(s, level)
        here, alone = set(d.arm), s["goes on"].copy()
        for arm, others in ((a, o) for a, o in SECOND.items() if a in here):
            for other in (o for o in others if o in here):
                keep = part.index.get_level_values(1).unique()
                s.loc[arm, f"beats {other}"] = passes(summary(compare(d[d.arm.isin([arm, other]) & d.table.isin(keep)], other)), level).iloc[0]
                if arm != "own_shape_both":  # a control, not an idea
                    alone[arm] = alone[arm] and s.loc[arm, f"beats {other}"]
        s.insert(0, "goes on after all", alone)
        print(f"\n{name}: {part.index.get_level_values(1).nunique()} tables, against {base}")
        print(s.sort_values("dI").round(DIGITS).to_string(na_rep="", float_format=lambda v: f"{v:g}"))
    order = x.index.get_level_values(1).map(np.log(events))
    print("\nrank correlation with the number of events: dI (positive = helps small tables), dC (negative = helps small tables)")
    print(x[["dI", "dC"]].assign(events=order).groupby(level=0).corr("spearman").xs("events", level=1)[["dI", "dC"]].round(2).T.to_string())
    k = d[d.arm == base].groupby("table")[["ibs", "ibs_km", "c"]].mean()
    print("\nskill of the base over the curve without features, percent:", (100 * (1 - k.ibs / k.ibs_km)).round(1).to_dict())
    d["own"] = 100 * np.log(d.ibs_own / d.ibs)  # what the common repair changed: positive = the model's own curves were worse
    d["cap"] = (d.rounds >= 2000) & ~d.arm.isin(["ridge", "theories"])  # their "rounds" are something else
    if "ibs_law" in d:
        d["law"] = 100 * np.log(d.ibs_law / d.ibs)  # negative = a Weibull law mixed into the baseline makes better curves
    if "theta" in d:
        d["no theta"] = (d.theta == 0).where(d.theta.notna())
    print("\nabout the fits: rounds, share stopped by the limit of rounds, slope of the repair, own curves against repaired ones, a law in the baseline, share of theta = 0")
    print(d.groupby("arm")[[k for k in ("rounds", "cap", "slope", "own", "law", "no theta", "second") if k in d]].mean().round(2).to_string(na_rep=""))
