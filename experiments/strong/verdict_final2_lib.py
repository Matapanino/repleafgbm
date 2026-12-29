"""The library against the best of 20 CatBoost settings, on the cells of the second final comparison; read once: ``python3 verdict_final2_lib.py dev3_final.json final2_*.jsonl lib.jsonl``"""
import json
import sys

import pandas as pd
from verdict_final2 import OURS, RIVAL, f, line, read

LIB = "N_full_slow_refit"

if __name__ == "__main__":
    d = pd.DataFrame([json.loads(row) for p in sys.argv[2:] for row in open(p)])
    try:
        info, t = read(json.load(open(sys.argv[1])), d[d.arm.isin([LIB, RIVAL, OURS, "E_slow_refit", "C_best"])], {LIB, RIVAL, OURS, "E_slow_refit", "C_best"})
    except ValueError as reason:
        sys.exit(f"not read: {reason}")
    v, good = line(f"{LIB} against {RIVAL}", t[LIB] - t[RIVAL])
    print("RESULT:", "the library with every part on beats the best of 20 CatBoost settings" if good else "no difference shown", "| clearly" if good and f(v.mean()) <= -3 else "")
    print("== only descriptive")
    for b in ("E_slow_refit", OURS, "C_best"):
        line(f"{LIB} against {b}", t[LIB] - t[b])
    for name in ("task", "stratum"):
        print("  by", name, {k: (len(q), round(f(q.mean()), 2), round(f(q.median()), 2), int((q < 0).sum())) for k, q in v.groupby(info[name].reindex(v.index))})
