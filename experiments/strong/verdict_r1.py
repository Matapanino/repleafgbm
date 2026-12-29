"""Read r1 by the rules written in LOG.md before launch. ``python3 verdict_r1.py r1.jsonl p1.jsonl``"""
import json
import sys
from pathlib import Path

import analyze as A
import numpy as np
import pandas as pd
from scipy import stats
from verdict_i1 import with_floor

f = lambda v: float(100 * np.expm1(v))


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    bad = [(r["dataset"], r["arm"], str(r["error"])[:120]) for r in rows if r.get("error")]
    print("cells", len({(r["dataset"], r["seed"]) for r in rows}), "of 42, errors", len(bad), bad[:5])
    info = {r["name"]: r.get("classes") or 0 for r in json.loads((Path(__file__).parent / "dev2_cat.json").read_text())}
    d = with_floor(pd.concat([A.load(sys.argv[1:2]), A.load(sys.argv[2:3])]), info)
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    out, table = {}, {}
    for a, b in (("S_cat", "S"), ("S_fn_cat", "S_full_node"), ("rl_obl_sets", "rl_obl"), ("rl_obl_pairs_sets", "rl_obl_pairs")):
        v = table[a] = (t[a] - t[b]).dropna().groupby(level=0).mean()
        p = stats.wilcoxon(v).pvalue
        out[a] = v.median() <= np.log(0.995) and p < 0.05
        print(f"{'broad' if out[a] else 'no':<6}{a + ' against ' + b:<40}mean {f(v.mean()):+.2f} median {f(v.median()):+.2f} p {p:.4f} better on {(v < 0).sum()} of {len(v)}, without the 3 best {f(v.sort_values()[3:].mean()):+.2f}")
    print(pd.DataFrame(table).map(f).round(1).sort_values("S_fn_cat").to_string())
    print("reading:", "fix the errors first" if bad else "the port differs from the prototype" if out["S_cat"] else "the sets need the lines" if out["S_fn_cat"] else "the broad gain of i1 does not repeat on these splits")


if __name__ == "__main__":
    main()
