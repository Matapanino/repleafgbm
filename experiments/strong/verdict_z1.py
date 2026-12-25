"""Read z1 next to u1 by the rules written in LOG.md before launch: ``python3 verdict_z1.py z1.jsonl u1.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

f, FLOOR, OURS, RIVAL = (lambda v: float(100 * np.expm1(v))), 0.01, "E_slow_refit", "G_lin_half_refit"
K = ["dataset", "seed"]


def line(name, x):
    v = x.groupby(level=0).mean()
    lo, hi = stats.t.interval(0.95, len(v) - 1, v.mean(), stats.sem(v))
    print(f"{name:<44} n {len(v):>2} mean {f(v.mean()):+6.2f} [{f(lo):+.2f}, {f(hi):+.2f}] median {f(v.median()):+.2f} better on {(v < 0).sum()}, both splits {[round(f(m), 1) for m in x.groupby(level=1).mean()]}, p {stats.wilcoxon(v).pvalue:.4f}")
    return v


def main():
    new, old = (pd.DataFrame(map(json.loads, open(p))) for p in sys.argv[1:3])
    bad = new[new.error.notna()] if "error" in new else new[:0]
    if len(bad) or len(new.drop_duplicates(K)) != 70 or new.arm.nunique() != 7 or len(new) != 490:
        sys.exit(f"not read: {len(bad)} failed fits, {len(new)} of 490 rows")
    m = new[new.arm == "L_shipped"].merge(old[old.arm == "L_shipped"], on=K)
    print("the library repeats its u1 result in", int(np.isclose(m.test_x, m.test_y, rtol=1e-6).sum()), "of", len(m), "cells")
    # loss of a constant guess: from R2 of the same rows for regression, equal odds for classes
    classes = {r["name"]: r.get("classes") or 2 for r in json.loads((Path(__file__).parent / "dev2.json").read_text())}
    b = old[old.arm == "E_base"].set_index(K)
    guess = pd.Series({k: r.test / np.sqrt(max(1 - r.test2, 1e-12)) if r.task == "regression" else np.log(max(2, classes[k[0]])) for k, r in b.iterrows()})
    d = pd.concat([new[new.arm != "L_shipped"], old])
    loss = d.pivot_table(index=K, columns="arm", values="test")
    t = np.log(loss.add(FLOOR * guess.reindex(loss.index), axis=0))
    reg = b.task.groupby(level=0).first() == "regression"
    share = (loss.C_tuned_slow_refit / guess.reindex(loss.index)).groupby(level=0).mean()
    quiet = share.index[(share < 0.2) & reg.reindex(share.index)]
    part = {"all tables": share.index, "quiet regression": quiet, "other regression": reg.index[reg].difference(quiet), "classes": reg.index[~reg]}
    for a, r in ((OURS, RIVAL), (OURS, "G_plain_half_refit"), (OURS, "C_tuned_slow_refit"), (RIVAL, "G_plain_half_refit"), (RIVAL, "C_tuned_slow_refit")):
        print(f"== {a} against {r}")
        for name, names in part.items():
            v = line("   " + name, (t[a] - t[r])[t.index.get_level_values(0).isin(names)])
            if r == RIVAL or name == "quiet regression":
                print("      ", v.sort_values().map(f).round(1).to_dict() if len(v) < 20 else {**v.sort_values().tail(6).map(f).round(1)})
    x = t[OURS] - t[RIVAL]
    v = x.groupby(level=0).mean()
    q = v[quiet]
    copied = f(q.mean()) > -2 or f(q.median()) > -2
    print("THE SWITCH DOES WHAT THE RECIPE DOES on quiet regression:", copied, "| behind by more than 5% on both splits:", sorted(v.index[(x.groupby(level=0).min() > np.log(1.05))]))
    print("rounds at the limit:", new[new.rounds >= 9990].groupby("arm").size().to_dict())


if __name__ == "__main__":
    main()
