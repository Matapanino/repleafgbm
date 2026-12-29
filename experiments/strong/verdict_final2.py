"""Read the second final comparison, once, by the rule written in LOG.md before launch: ``python3 verdict_final2.py dev3_final.json final2_*.jsonl``"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

FLOOR, OURS, RIVAL, SPLITS, K = 0.01, "P8_slow_refit", "C_half_refit", (0, 1), ["dataset", "seed"]
ARMS = {OURS, RIVAL, "E_slow_refit", "C_best", "C8_half_refit"}


def f(v):
    return float(100 * np.expm1(v))


def line(name, x):
    """One vote per table. A win needs the signed-rank test, the mean, the median and both splits."""
    v = x.groupby(level=0).mean()
    p, (lo, hi) = stats.wilcoxon(v).pvalue, stats.t.interval(0.95, len(v) - 1, v.mean(), stats.sem(v))
    each = x.groupby(level=1).mean()
    print(f"{name:<36} n {len(v)} mean {f(v.mean()):+.2f} [{f(lo):+.2f}, {f(hi):+.2f}] median {f(v.median()):+.2f} p {p:.5f} better {(v < 0).sum()} worse {(v > 0).sum()} splits {[round(f(m), 2) for m in each]}")
    return v, bool(p < 0.05 and v.mean() < 0 and v.median() < 0 and (each < 0).all())


def read(tables, d, arms=frozenset(ARMS)):
    """The log of the loss per cell and arm, or the reason why nothing may be read yet."""
    info = pd.DataFrame([r for r in tables if r["role"] == "dev"]).set_index("name")
    if "error" in d and d.error.notna().any():
        raise ValueError(f"{int(d.error.notna().sum())} failed fits; repair them first")
    want = {(n, s, a) for n in info.index for s in SPLITS for a in arms}
    have = set(d[[*K, "arm"]].itertuples(index=False, name=None))
    if want != have or len(d) != len(want):
        raise ValueError(f"{len(want - have)} results missing, {len(have - want)} not planned, {len(d) - len(have)} double")
    g = d.groupby(K).guess
    if not np.allclose(g.max(), g.min(), rtol=1e-9):
        raise ValueError("the two sides were not tested on the same rows")
    return info, np.log(d.assign(loss=d.test + FLOOR * d.guess).pivot(index=K, columns="arm", values="loss"))


def main():
    d = pd.DataFrame([json.loads(row) for p in sys.argv[2:] for row in open(p)])
    try:
        info, t = read(json.load(open(sys.argv[1])), d)
    except ValueError as reason:
        sys.exit(f"not read: {reason}")
    print("== THE COMPARISON")
    v, good = line(f"{OURS} against {RIVAL}", t[OURS] - t[RIVAL])
    print("RESULT:", "our choice of eight beats the best of 20 CatBoost settings" if good else "no difference shown",
          "| clearly (mean -3 or lower, also set beforehand)" if good and f(v.mean()) <= -3 else "| not clearly" if good else "",
          "| tables better / worse by more than 2%:", int((v < np.log(0.98)).sum()), int((v > np.log(1.02)).sum()), "| by more than 5%:", int((v < np.log(0.95)).sum()), int((v > np.log(1.05)).sum()))
    s = v.sort_values()
    print("without the five best and the five worst tables:", round(f(s[5:-5].mean()), 2), "best", s.head(5).map(f).round(1).to_dict(), "worst", s.tail(5).map(f).round(1).to_dict())
    print("== only descriptive")
    for a, b in (("E_slow_refit", RIVAL), (OURS, "E_slow_refit"), (OURS, "C8_half_refit"), (OURS, "C_best"), (RIVAL, "C8_half_refit"), (RIVAL, "C_best")):
        line(f"{a} against {b}", t[a] - t[b])
    rival = d[d.arm == RIVAL].groupby("dataset")
    quiet = (info.task == "regression") & (rival.test.mean() / rival.guess.mean() < 0.2).reindex(info.index)
    groups = dict(task=info.task, kind=info.stratum, quiet=quiet.map({True: "regression CatBoost predicts well", False: "all others"}),
                  rows=pd.cut(info.n * 0.6, [0, 1000, 6000, np.inf], labels=["to 1000", "to 6000", "more"]))
    for name, g in groups.items():
        print("  by", name, {str(k): (len(q), round(f(q.mean()), 2), round(f(q.median()), 2), int((q < 0).sum())) for k, q in v.groupby(g.reindex(v.index), observed=True)})
    raw = np.log(d.pivot(index=K, columns="arm", values="test").clip(lower=1e-12))
    print("  without the floor", round(f((raw[OURS] - raw[RIVAL]).groupby(level=0).mean().mean()), 2), "| hours", (d.groupby("arm").sec.sum() / 3600).round(1).to_dict())
    if "trial" in d:
        print("  our choice", d[d.arm == OURS].trial.value_counts().sort_index().to_dict(), "| CatBoost's: a default", int((d[d.arm == RIVAL].trial < 2).sum()), "of", int((d.arm == RIVAL).sum()))


if __name__ == "__main__":
    main()
