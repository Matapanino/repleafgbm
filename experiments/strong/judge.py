"""k settings of ours against k settings of CatBoost, both chosen on validation: the comparison that counts.

    python3 judge.py f1.jsonl g1.jsonl [more results] --ours S_full_node L_full_node ... --seed 3

CatBoost's settings are its first k trials, as a user would run them; ours are taken in the order given,
so the order must be fixed before the results are seen.
"""
import argparse
import json

import numpy as np
import pandas as pd

CATS = ["cat_default", "cat_td"] + [f"cat_tuned#{i}" for i in range(2, 20)]


def load(paths):
    d = pd.DataFrame([json.loads(line) for p in paths for line in open(p)])
    if "error" in d:
        d = d[d.error.isna()]
    return d.drop_duplicates(["dataset", "seed", "arm"])


def choose(d, arms):
    """Test loss (log) of the arm with the lowest validation loss, per table and split; needs every arm."""
    v = d[d.arm.isin(arms)].pivot_table(index=["dataset", "seed"], columns="arm", values="valid").reindex(columns=arms).dropna()
    t = np.log(d[d.arm.isin(arms)].pivot_table(index=["dataset", "seed"], columns="arm", values="test").clip(lower=1e-9)).reindex(v.index)
    return pd.Series([t.loc[i, v.loc[i].idxmin()] for i in v.index], index=v.index, dtype=float)


def compare(ours, theirs, keep=None):
    q = (ours - theirs).dropna().groupby(level=0).mean()
    if keep is not None:
        q = q[q.index.isin(keep)]
    a = q.to_numpy()
    b = a[np.random.default_rng(0).integers(0, len(a), (4000, len(a)))].mean(1)
    f = lambda x: 100 * np.expm1(x)
    return dict(n=len(a), mean=f(a.mean()), lo=f(np.quantile(b, 0.05)), hi=f(np.quantile(b, 0.95)), median=f(np.median(a)), win=float((a < 0).mean()), by_table=q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ours", nargs="+", required=True)
    ap.add_argument("--seed", type=int, nargs="+", default=[3])
    a = ap.parse_args()
    d = load(a.paths)
    d = d[d.seed.isin(a.seed)]
    info = d.drop_duplicates("dataset").set_index("dataset")
    show = lambda name, r: print(f"{name:<34}{r['mean']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] median {r['median']:+.2f} better on {r['win']:.0%} of {r['n']}")
    have = [c for c in CATS if c in set(d.arm)]
    for k in sorted({1, 2, 4, 8, len(have)} & set(range(1, len(have) + 1))):
        mine = a.ours[:k]
        show(f"ours {len(mine)} against CatBoost {k}", compare(choose(d, mine), choose(d, have[:k])))
    ours, cat = choose(d, a.ours), choose(d, have)
    show("our first setting against all", r := compare(choose(d, a.ours[:1]), cat))
    for t in ("regression", "binary", "multiclass"):
        show(f"  all against all, {t}", compare(ours, cat, set(info.index[info.task == t])))
    for name, keep in (("n < 2000", info.n < 2000), ("2000 to 6000", (info.n >= 2000) & (info.n < 6000)), ("n >= 6000", info.n >= 6000)):
        show(f"  all against all, {name}", compare(ours, cat, set(info.index[keep])))
    q = compare(ours, cat)["by_table"].sort_values()
    print("best ", {k: round(100 * np.expm1(v), 1) for k, v in q.head(6).items()})
    print("worst", {k: round(100 * np.expm1(v), 1) for k, v in q.tail(6).items()})


if __name__ == "__main__":
    main()
