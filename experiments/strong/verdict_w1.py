"""Read w1 and w2 by the rules written in LOG.md before launch. ``python3 verdict_w1.py w1.jsonl w2.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import verdict_s1 as V

HERE, FLOOR, f = Path(__file__).parent, 0.01, V.f


def main():
    info = pd.DataFrame([r for m in ("splits.json", "dev2.json") for r in json.loads((HERE / m).read_text())]).drop_duplicates("name").set_index("name")
    d = pd.concat([pd.DataFrame(map(json.loads, open(p))) for p in sys.argv[1:]])
    bad = d[d.error.notna()] if "error" in d else d[:0]
    print("cells", d.groupby(["dataset", "seed"]).ngroups, "tables", d.dataset.nunique(), "errors", len(bad), bad[["dataset", "seed", "arm", "error"]].values.tolist()[:4] if len(bad) else "")
    d["loss"] = d.test + FLOOR * d.guess
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss"))
    # Split numbers differ between the two sets: 0 and 1 are the first and the second split of a table.
    t.index = pd.MultiIndex.from_arrays([t.index.get_level_values(0), t.groupby(level=0).cumcount()])
    name = t.index.get_level_values(0)
    of = lambda test: name.map(test).to_numpy(bool)
    cats, scalar = of(lambda k: info.n_cat[k] > 0), of(lambda k: info.task[k] != "multiclass")
    print("== THE QUESTION")
    good = V.line("N_full against N_shipped", t.N_full - t.N_shipped)
    print("RESULT:", "the bundle goes to main as an opt-in setting" if good else "the bundle stays on the research branch")
    print("== each part, given all the others (a part belongs to the bundle if leaving it out is worse on average and on both splits)")
    for arm, part, rows in (("N_nolines", "linear_steps", scalar), ("N_nopairs", "split_pairs", scalar | ~scalar), ("N_nosets", "level_cat_subsets", cats), ("N_leafwise", "oblivious growth", scalar | ~scalar)):
        x = (t.N_full - t[arm])[rows]
        V.line(f"with {part}, against without", x)
        both = x.groupby(level=1).mean()
        print("       ", "IN " if x.groupby(level=0).mean().mean() < 0 and (both < 0).all() else "OUT", "per split", [round(f(v), 2) for v in both])
    print("== the port: equal to the research trainer if the mean is within 1% and the interval within 2%")
    V.line("N_full against P_line (no multiclass)", (t.N_full - t.P_line)[scalar])
    print("== only descriptive")
    for a, b in (("N_shipped", "C_td"), ("N_full", "C_td"), ("N_nopairs", "C_td")):
        V.line(f"{a} against {b} (one setting)", t[a] - t[b])
    v = (t.N_full - t.N_shipped).groupby(level=0).mean()
    for by, group in (("task", info.task), ("categories", (info.n_cat > 0).map({True: "some", False: "none"}))):
        print("  by", by, {str(k): (len(g), round(f(g.mean()), 2), round(f(g.median()), 2)) for k, g in v.groupby(group.reindex(v.index))})
    print("  tables worse by more than 5%:", v[v > np.log(1.05)].map(f).round(1).to_dict())
    print("  hours", (d.groupby("arm").sec.sum() / 3600).round(2).to_dict())


if __name__ == "__main__":
    main()
