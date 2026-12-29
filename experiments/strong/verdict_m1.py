"""Read m1 by the rules written in LOG.md before launch: may `split_pairs` and `grow_policy="oblivious"` go to main as opt-in features?

    python3 verdict_m1.py m1.jsonl i1.jsonl i2.jsonl
"""
import json
import sys
from pathlib import Path

import analyze as A
import numpy as np
from judge import CATS, choose
from scipy import stats
from verdict_i1 import with_floor

PAIRS = {"pairs on shared-split trees": ("rl_obl_pairs", "rl_obl"), "pairs on leaf-wise trees": ("rl_const_pairs", "rl_const"), "oblivious against symmetric": ("rl_obl", "rl_sym")}


def read(q):
    """One table is one vote; `q` holds log ratios indexed by (table, split)."""
    v = q.groupby(level=0).mean()
    half = v.std(ddof=1) / np.sqrt(len(v)) * stats.t.ppf(0.975, len(v) - 1)
    f = lambda a: round(float(100 * np.expm1(a)), 2)
    s = v.sort_values()
    return dict(n=len(v), mean=f(v.mean()), lo=f(v.mean() - half), hi=f(v.mean() + half), median=f(v.median()), win=float((v < 0).mean()), splits=[f(x.mean()) for _, x in q.groupby(level=1)],
                trimmed=f(s[3:].mean()), worst=[(k, f(x)) for k, x in s[::-1][:3].items()])


def holds(r):
    return r["hi"] < 0 and max(r["splits"]) < 0 and len(r["splits"]) == 2 and r["win"] > 0.5


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    bad = [(r["dataset"], r["arm"], str(r["error"])[:120]) for r in rows if r.get("error")]
    print("cells", len({(r["dataset"], r["seed"]) for r in rows}), "errors", len(bad), bad[:5])
    info = {r["name"]: r.get("classes") or 0 for r in json.loads((Path(__file__).parent / "dev2.json").read_text())}
    d = with_floor(A.load(sys.argv[1:]), info)
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    out = {}
    show = lambda n, r: print(f"{n:<44}{r['mean']:+6.2f} 95% [{r['lo']:+.2f}, {r['hi']:+.2f}] median {r['median']:+.2f} better on {r['win']:.0%} of {r['n']}, splits {r['splits']}, without the 3 best {r['trimmed']:+.2f}, worst {r['worst']}")
    for n, (a, b) in PAIRS.items():
        out[n] = read((t[a] - t[b]).dropna())
        show(n, out[n])
    ok = not bad
    print("split_pairs goes in:", ok and holds(out["pairs on shared-split trees"]) and out["pairs on leaf-wise trees"]["mean"] < 0)
    print("oblivious goes in:", ok and holds(out["oblivious against symmetric"]))
    if all(c in set(d.arm) for c in CATS):
        for a in ("rl_shipped", "rl_obl_pairs"):
            show(f"{a} against 20 CatBoost trials", read((t[a].dropna() - choose(d, CATS)).dropna()))


if __name__ == "__main__":
    main()
