"""Read the final comparison, once, by the rule written in LOG.md before launch.

``python3 verdict_final.py final_s0.jsonl final_s1.jsonl [results_h1.jsonl]``
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import verdict_s1 as V

HERE, FLOOR, OURS, RIVAL = Path(__file__).parent, 0.01, "E_slow_refit", "C_half_refit"
f = V.f


def main():
    paths = [p for p in sys.argv[1:] if "h1" not in Path(p).name]
    info = pd.DataFrame([r for r in json.loads((HERE / "splits.json").read_text()) if r["role"] == "holdout"]).set_index("name")
    d = pd.DataFrame([json.loads(line) for p in paths for line in open(p)])
    cells = {(n, s) for n in info.index for s in (0, 1)}
    failed = d[d.error.notna()] if "error" in d else d[:0]
    missing = cells - set(d[d.arm == OURS].set_index(["dataset", "seed"]).index)
    if len(failed) or missing or set(d.dataset) - set(info.index):
        sys.exit(f"not read: {len(failed)} failed fits, {len(missing)} cells missing; repair them first {failed.to_dict('records')[:3]}")
    d["loss"] = d.test + FLOOR * d.guess
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss"))
    x = t[OURS] - t[RIVAL]
    print("== THE COMPARISON:", len(x), "cells")
    good = V.line(f"{OURS} against {RIVAL}", x)
    v = x.groupby(level=0).mean()
    print("RESULT:", "the recipe beats the best of 20 CatBoost settings" if good else "no difference shown", "| tables better / worse by more than 2%:",
          int((v < np.log(0.98)).sum()), int((v > np.log(1.02)).sum()), "| by more than 5%:", int((v < np.log(0.95)).sum()), int((v > np.log(1.05)).sum()))
    s = v.sort_values()
    print("without the three best and the three worst tables:", round(f(s[3:-3].mean()), 2), "| per split", [round(f(g.mean()), 2) for _, g in x.groupby(level=1)])
    print("best", s.head(5).map(f).round(1).to_dict(), "worst", s.tail(5).map(f).round(1).to_dict())
    task, rival = info.task.reindex(v.index), d[d.arm == RIVAL].groupby("dataset")
    quiet = (task == "regression") & ((rival.test.mean() / rival.guess.mean()).reindex(v.index) < 0.2)
    print("== SECOND READING, fixed 2026-12-25 13:43 before any score was seen: regression that CatBoost itself predicts well (loss below 0.2 of a guess)")
    q = v[quiet]
    held = len(q) >= 8 and f(q.median()) <= -3 and q.mean() < 0 and (q < 0).mean() >= 0.75 and all(m < 0 for m in x[x.index.get_level_values(0).isin(q.index)].groupby(level=1).mean())
    print("  ", "HOLDS" if held else "does not hold", "|", len(q), "tables, mean", round(f(q.mean()), 2), "median", round(f(q.median()), 2), "better on", int((q < 0).sum()), q.map(f).round(1).to_dict())
    print("   all others:", len(v) - len(q), "tables, mean", round(f(v[~quiet].mean()), 2), "median", round(f(v[~quiet].median()), 2), "better on", int((v[~quiet] < 0).sum()))
    print("== only descriptive")
    for a, b in (("E_slow", "C_half"), ("E_base", "C_best"), ("E_slow", "C_top5"), ("E_slow_refit", "E_slow"), ("C_half_refit", "C_half"), ("C_half", "C_best"), ("C_top5", "C_best")):
        V.line(f"{a} against {b}", t[a] - t[b])
    for name, group in (("task", info.task), ("training rows", pd.cut(info.n * 0.6, [0, 1000, 6000, np.inf], labels=["to 1000", "to 6000", "more"])),
                        ("categories", (info.n_cat > 0).map({True: "some", False: "none"}))):
        print("  by", name, {str(k): (len(g), round(f(g.mean()), 2), round(f(g.median()), 2)) for k, g in v.groupby(group.reindex(v.index), observed=True)})
    raw = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    print("  without the floor", round(f((raw[OURS] - raw[RIVAL]).groupby(level=0).mean().mean()), 2))
    caps = {"E_slow": 20000, "C_half": 20000, "E_base": 3000}
    print("  fits at the round limit", {a: int((d[d.arm == a].rounds >= 0.99 * c).sum()) for a, c in caps.items()}, "hours", (d.groupby("arm").sec.sum() / 3600).round(1).to_dict())
    h1 = [p for p in sys.argv[1:] if "h1" in Path(p).name]
    if h1:
        h = pd.DataFrame(map(json.loads, open(h1[0])))
        h["base"] = h.arm.str.split("#").str[0]
        h = h.loc[h.groupby(["dataset", "base"]).valid.idxmin()]
        g = d[(d.arm == "E_base") & (d.seed == 0)].set_index("dataset")
        for b in ("lgb_tuned", "xgb_tuned", "cat_tuned"):
            q = h[h.base == b].set_index("dataset").reindex(g.index)
            w = np.log(g.loss) - np.log(q.test + FLOOR * g.guess)
            print(f"  E_base against the best of 20 {b} (split 0, 3000 rounds): mean {f(w.mean()):+.2f} median {f(w.median()):+.2f} better on {(w < 0).sum()} of {len(w)}")


if __name__ == "__main__":
    main()
