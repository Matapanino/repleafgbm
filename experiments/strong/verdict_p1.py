"""Read p1 by the rules written in LOG.md before launch: may `level_cat_subsets` go to main? ``python3 verdict_p1.py p1.jsonl``"""
import json
import sys
from pathlib import Path

import analyze as A
import numpy as np
import pandas as pd
from verdict_i1 import with_floor
from verdict_m1 import holds, read

PAIRS = [("rl_sym_sets", "rl_sym"), ("rl_obl_sets", "rl_obl"), ("rl_obl_pairs_sets", "rl_obl_pairs"), ("rl_sym_sets100", "rl_sym"), ("rl_obl_sets100", "rl_obl")]


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    bad = [(r["dataset"], r["arm"], str(r["error"])[:120]) for r in rows if r.get("error")]
    print("cells", len({(r["dataset"], r["seed"]) for r in rows}), "errors", len(bad), bad[:5])
    info = {r["name"]: r.get("classes") or 0 for r in json.loads((Path(__file__).parent / "dev2_cat.json").read_text())}
    d = A.load(sys.argv[1:2])
    d = with_floor(pd.concat([d, d[d.arm == "rl_obl"].assign(arm="S_full_node")]), info)  # the floor needs one arm that ran everywhere
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    out = {}
    for a, b in PAIRS:
        r = out[a] = read((t[a] - t[b]).dropna())
        print(f"{'HOLDS' if holds(r) else 'no':<6}{a + ' against ' + b:<42}{r['mean']:+6.2f} 95% [{r['lo']:+.2f}, {r['hi']:+.2f}] median {r['median']:+.2f} better on {r['win']:.0%} of {r['n']}, splits {r['splits']}, without the 3 best {r['trimmed']:+.2f}, worst {r['worst']}")
    print("goes in for symmetric trees:", not bad and holds(out["rl_sym_sets"]), "| for oblivious trees, if m1 lets those in:", not bad and holds(out["rl_obl_sets"]))


if __name__ == "__main__":
    main()
