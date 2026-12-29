"""Read u1 by the rules written in LOG.md before launch. ``python3 verdict_u1.py u1.jsonl i1.jsonl i2.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import verdict_s1 as V

V.INFO = {r["name"]: r.get("classes") or 0 for r in json.loads((Path(__file__).parent / "dev2.json").read_text())}
STEPS = [("E_refit", "E_base"), ("E_slow_refit", "E_slow"), ("E_slow_refit", "E_refit"), ("C_tuned_refit", "C_tuned"), ("C_tuned_slow_refit", "C_tuned_slow"), ("L_shipped_refit", "L_shipped")]
LEVEL = [("E_slow_refit", "C_tuned_slow_refit"), ("E_slow_refit", "C_tuned_refit"), ("E_refit", "C_tuned_refit"), ("E_slow", "C_tuned_slow"), ("E_base", "C_tuned"), ("L_shipped_refit", "C_tuned_refit")]


def main():
    t, d = V.logs(sys.argv[1], "E_base", 70)
    ok = {a: V.line(f"{a} against {b}", t[a] - t[b]) for a, b in STEPS}
    print("-- against the best of 20 CatBoost trials; the first line is the one that counts")
    for a, b in LEVEL:
        V.line(f"{a} against {b}", t[a] - t[b])
    for step in ("refit", "slow_refit"):
        V.line(f"{step}: ours minus CatBoost's", (t[f"E_{step}"] - t.E_base) - (t[f"C_tuned_{step}"] - t.C_tuned))
    print("refit enters the recipe:", ok["E_slow_refit"], "| refit goes to the library:", ok["L_shipped_refit"])
    r = d[d.arm.str.endswith("refit")]
    print("refits that kept less than 95% of the rounds they were asked for:", r[r.rounds < 0.95 * r.asked][["dataset", "seed", "arm", "rounds", "asked"]].values.tolist())
    if len(sys.argv) > 2:
        old = pd.concat([pd.DataFrame(map(json.loads, open(p))) for p in sys.argv[2:]])
        k, raw = ["dataset", "seed"], pd.DataFrame(map(json.loads, open(sys.argv[1])))
        cb = old[old.arm.str.startswith("cat")]
        for name, was in (("C_tuned", cb.sort_values("valid").drop_duplicates(k)), ("E_base", old[old.arm == "S_fn_cat"])):
            m = raw[raw.arm == name].merge(was, on=k)
            print(f"{name} repeats the earlier run in", int(np.isclose(m.test_x, m.test_y, rtol=1e-6).sum()), "of", len(m))


if __name__ == "__main__":
    main()
