"""Read both complete runs together. python3 verdict_as1.py as1*.jsonl as2*.jsonl"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from arms_as1 import ARMS
from scipy.stats import wilcoxon

NAMES = [a for a, _, _ in ARMS]
KEY = ["dataset", "seed"]
COUNTS = ["levels", "miss_only", "miss_right", "all", "dir", "sum"]


def tables():
    """The same two sets as in the final comparisons."""
    here = Path(__file__).parent
    plan = {}
    for file, role, size in [("dev3_final.json", "dev", 91), ("splits.json", "holdout", 50)]:
        rows = json.loads((here / file).read_text())
        group = {r["name"]: r["task"] for r in rows if r["role"] == role}
        if len(group) != size or plan.keys() & group.keys():
            raise ValueError("unexpected table lists")
        plan.update(group)
    return plan


def pct(log_ratio):
    return 100 * np.expm1(log_ratio)


def pvalue(x):
    return wilcoxon(x).pvalue if np.any(x) else 1.0


def decide(x, control=None):
    """Rows are tables and columns are splits. All inputs are log ratios against base."""
    v = x.mean(axis=1)
    if not (v.mean() < 0 and np.median(v) <= 0 and (x.mean(axis=0) < 0).all()):
        return "no"
    if control is not None:
        diff = (x - control).mean(axis=1)
        if not (diff.mean() < 0 and pvalue(diff) < 0.05):
            return "no"
    if pct(v.mean()) <= -1.5 and np.sort(v)[1:].mean() < 0:
        return "enough"
    return "real but small" if pvalue(v) < 0.01 else "no"


def read(d):
    """Validate the full grid and diagnostics before reporting any score."""
    plan = tables()
    if "error" in d and d.error.notna().any():
        raise ValueError("failed fits")
    want = {(n, s, a) for n in plan for s in (2, 3) for a in NAMES}
    have = set(d[[*KEY, "arm"]].itertuples(index=False, name=None))
    if want != have or len(d) != len(want):
        raise ValueError(
            f"{len(want - have)} missing, {len(have - want)} extra, {len(d) - len(have)} double"
        )
    if not (d.dataset.map(plan) == d.task).all() or not d.many.isin([True, False]).all():
        raise ValueError("invalid table metadata")
    if (d.groupby(KEY).guess.nunique() != 1).any() or (
        d.groupby("dataset").many.nunique() != 1
    ).any():
        raise ValueError("inconsistent cells")
    loss = d.test + 0.01 * d.guess
    if not (np.isfinite(loss) & (loss > 0) & (d.test >= 0) & (d.guess >= 0)).all():
        raise ValueError("invalid loss")
    counts = pd.DataFrame(d.split_counts.tolist(), index=d.index)[COUNTS]
    if not ((counts >= 0) & (counts % 1 == 0)).all().all():
        raise ValueError("invalid split counts")
    t = d.assign(loss=loss).pivot(index=KEY, columns="arm", values="loss")
    return np.log(t.div(t.base, axis=0)), counts.groupby(d.arm).sum()


def report(d):
    x, counts = read(d)
    v = x.groupby(level=0).mean()
    info = d.groupby("dataset").first().loc[v.index]
    enough = []
    print("Against base, percent change in floored loss")
    for a in ("miss", "all", "dir", "sum", "four"):
        m = x[a].unstack().to_numpy()
        c = x[a + "0"].unstack().to_numpy() if a in ("dir", "sum") else None
        result = decide(m, c)
        if result == "enough":
            enough.append(a)
        z = v[a]
        print(
            a,
            result,
            f"mean {pct(z.mean()):+.3f} median {pct(z.median()):+.3f}",
            f"p {pvalue(z):.5g} splits {pct(m.mean(axis=0)).round(3)}",
            f"without best {pct(z.sort_values().iloc[1:].mean()):+.3f}",
        )
        if c is not None:
            delta = (m - c).mean(axis=1)
            print(f"  vs {a}0 mean {pct(delta.mean()):+.3f} p {pvalue(delta):.5g}")
    print("continue from " + ", ".join(enough) if enough else "accuracy search ends, turn to speed")
    print("Description only")
    order = pct(v.loc[info.many.astype(bool), "order"].mean())
    print(f"order on tables with 250+ levels {order:+.3f}")
    if order <= -0.5:
        print("rerun the relabelled recipe on each final comparison's own splits and add the leads")
    for a in NAMES:
        z = v[a].sort_values()
        print(a, f"mean {pct(z.mean()):+.3f} median {pct(z.median()):+.3f}")
        for group in ("task", "many"):
            for key, q in z.groupby(info[group]):
                print(
                    f"  {group}={key} n={len(q)} mean {pct(q.mean()):+.3f}",
                    f"median {pct(q.median()):+.3f}",
                )
        print("  best", pct(z.head()).round(3).to_dict())
        print("  worst", pct(z.tail()[::-1]).round(3).to_dict())
    print("Selected levels over all fitted rounds, including patience")
    print(counts.loc[NAMES].to_string())


if __name__ == "__main__":
    try:
        report(pd.DataFrame([json.loads(line) for p in sys.argv[1:] for line in open(p)]))
    except (KeyError, ValueError, TypeError) as reason:
        sys.exit(f"not read: {reason}")
