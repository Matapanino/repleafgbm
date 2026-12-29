"""Read i1 (and i2) by the rules written in LOG.md before launch: do the parts hold on unseen tables, and is CatBoost with 20 trials beaten?

    python3 verdict_i1.py i1.jsonl [i2.jsonl]
"""
import argparse
import json
from pathlib import Path

import analyze as A
import numpy as np
from judge import CATS, choose

FLOOR = 0.01  # of the loss of a constant guess: tables that everything fits almost perfectly no longer decide a mean
# part -> arm, reference, group it was kept for (None: all tables)
PARTS = {"lines": ("S_full_node", "S", None), "smooth model, careful (first choice)": ("S_fn_smooth_safe", "S_full_node", None), "smooth model": ("S_fn_smooth", "S_full_node", None),
         "smooth model, metric judged": ("S_fn_smooth_pick", "S_full_node", None), "careful against the linear kernel": ("S_fn_smooth_safe", "S_fn_smooth_lin", None),
         "level sets": ("S_fn_cat", "S_full_node", "categorical"), "careful with level sets": ("S_safe_cat", "S_fn_smooth_safe", "categorical"),
         "careful, half the rate": ("S_safe_lr025", "S_fn_smooth_safe", None)}
OURS = ["S_fn_smooth_safe", "S_safe_lr025", "S_safe_cat", "L_full_node"]  # the order is fixed; the first is the claim


def floors(df, classes):
    """Loss of a constant guess per cell: the target's spread for regression, equal odds for classes."""
    b = df[df.arm == "S_full_node"].set_index(["dataset", "seed"])
    return {k: r.test / np.sqrt(max(1 - r.test2, 1e-12)) if r.task == "regression" else np.log(max(2, classes[k[0]])) for k, r in b.iterrows()}


def with_floor(df, classes, floor=FLOOR):
    s = floors(df, classes)
    df = df[[k in s for k in zip(df.dataset, df.seed)]].copy()
    df["test"] = df.test + floor * np.array([s[k] for k in zip(df.dataset, df.seed)])
    return df


def summary(x):
    """Mean of log ratios indexed by (table, split): one table is one vote."""
    t = x.groupby(level=0).mean()
    v = t.to_numpy()
    b = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].mean(1)
    f = lambda a: float(100 * np.expm1(a))
    return dict(n=len(v), mean=f(v.mean()), lo=f(np.quantile(b, 0.05)), hi=f(np.quantile(b, 0.95)), win=float((v < 0).mean()), seeds=[round(f(q.mean()), 2) for _, q in x.groupby(level=1)],
                worst=(t.idxmax(), round(f(v.max()), 1)), best=(t.idxmin(), round(f(v.min()), 1)))


def state(r):
    """HOLDS: interval below zero and both splits below zero. leans: both splits below zero. no: anything else."""
    return "no" if max(r["seeds"]) >= 0 or len(r["seeds"]) < 2 else "HOLDS" if r["hi"] < 0 else "leans"


def show(name, r):
    print(f"{state(r):<6}{name:<46}{r['mean']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] better on {r['win']:.0%} of {r['n']}, seeds {r['seeds']}, best {r['best']}, worst {r['worst']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--tables", default=str(Path(__file__).parent / "dev2.json"))
    a = ap.parse_args()
    info = {r["name"]: r for r in json.loads(Path(a.tables).read_text())}
    raw = A.load(a.paths)
    for name, df in (("with the floor (this one decides)", with_floor(raw, {k: r["classes"] for k, r in info.items()})), ("plain ratios", raw)):
        print(f"== {name}; tables {df.dataset.nunique()}")
        logs = np.log(df.pivot_table(index=["dataset", "seed"], columns="arm", values="test").clip(lower=1e-9))
        n, task = df.groupby("dataset").n.first(), df.groupby("dataset").task.first()
        groups = {"categorical": {k for k, r in info.items() if r.get("n_cat")}, **{t: set(task.index[task == t]) for t in ("regression", "binary", "multiclass")},
                  "n < 2000": set(n.index[n < 2000]), "n >= 6000": set(n.index[n >= 6000])}
        pick = lambda x, g: x if g is None else x[x.index.get_level_values(0).isin(groups[g])]
        for part, (arm, ref, group) in PARTS.items():
            show(part + (f" ({group})" if group else ""), summary(pick((logs[arm] - logs[ref]).dropna(), group)))
        have = [c for c in CATS if c in logs]
        lowest = lambda arms: choose(df, arms)
        for ours in ([OURS[0]], OURS):
            show(f"ours, {len(ours)} setting(s), against CatBoost {len(have)}", summary((lowest(ours) - lowest(have)).dropna()))
        for g in groups:
            show(f"  first setting against CatBoost {len(have)}, {g}", summary(pick((lowest(OURS[:1]) - lowest(have)).dropna(), g)))
        for rival in ("lgb_td", "xgb_td", "cat_td"):
            show(f"  first setting against {rival}", summary((logs[OURS[0]] - logs[rival]).dropna()))


if __name__ == "__main__":
    main()
