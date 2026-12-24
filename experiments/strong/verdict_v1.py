"""Read v1 and v2 by the rules written in LOG.md before launch. ``python3 verdict_v1.py v1.jsonl v2.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import verdict_s1 as V

HERE = Path(__file__).parent
SETS = {name: {r["name"]: r.get("classes") or 0 for r in json.loads((HERE / name).read_text())} for name in ("dev2.json", "splits.json")}
PAIR_HURTS, PAIR_WINS = ("fps_benchmark", "auction_verification"), ("naval_propulsion_plant", "polish_companies_bankruptcy", "SDSS17")
NAMED = {  # tables that must improve on both splits, by how many percent, and how many of them
    "V_nopair": (PAIR_HURTS, 15, 2), "V_charge": (PAIR_HURTS, 15, 2), "V_honest": (PAIR_HURTS, 15, 2), "V_run": (PAIR_HURTS, 15, 2),
    "V_leaf": (("naval_propulsion_plant", "sarcos"), 3, 2), "V_clip": ((), 0, 0),
    "V_names": (("video_transcoding", "auction_verification", "SGEMM_GPU"), 3, 2), "V_log": (("video_transcoding", "auction_verification", "fps_benchmark"), 10, 2),
    "V_two": (("covertype", "SGEMM_GPU", "fps_benchmark", "kr_vs_kp", "NATICUSdroid"), 2, 4)}
f = V.f


def main():
    logs, valid = [], []
    for path, name, base in ((sys.argv[1], "dev2.json", 70), (sys.argv[2], "splits.json", 74)):
        V.INFO = SETS[name]
        logs.append(V.logs(path, "V_base", base)[0])
        valid.append(pd.DataFrame(map(json.loads, open(path))).pivot_table(index=["dataset", "seed"], columns="arm", values="valid"))
    t, w = pd.concat(logs), pd.concat(valid)
    passed = {}
    for arm in [a for a in t if a.startswith("V_") and a != "V_base"]:
        x = t[arm] - t.V_base
        x = x[x.abs() > 1e-9] if arm in ("V_two", "V_names", "V_log") else x
        broad = V.line(f"{arm} against V_base, 72 tables", x)
        v = x.groupby(level=0).mean()
        names, size, many = NAMED.get(arm, ((), 0, 0))
        hit = [n for n in names if n in v.index and (x[n] < np.log(1 - size / 100)).all()]
        worse = [n for n, g in x.groupby(level=0) if (g > np.log(1.03)).all()]
        print(f"      named {len(hit)} of {len(names)} (asked {many}) {({n: [round(f(z), 1) for z in x[n]] for n in names if n in v.index})} | 3% worse on both splits: {worse}")
        passed[arm] = broad or (many > 0 and len(hit) >= many and f(v.mean()) < 0 and f(v.median()) < 0.1)
    print("-- chosen by validation loss instead of always on")
    for arm in ("V_nopair", "V_honest", "V_run", "V_charge", "V_leaf", "V_two", "V_names", "V_log", "V_leafwise"):
        pick = (w[arm] < w.V_base).reindex(t.index)
        V.line(f"V_base or {arm}", (t[arm] - t.V_base).where(pick, 0.0))
    print("-- where the gain of two-level columns comes from; the log link for CatBoost; the simple lines")
    V.line("V_two_nopair against V_nopair", t.V_two_nopair - t.V_nopair)
    s = t.V_two_sums - t.V_two
    for n in ("covertype", "SGEMM_GPU", "fps_benchmark", "kr_vs_kp", "NATICUSdroid", "connect_4"):
        print("     ", n, "sums of up to six against two", [round(f(z), 1) for z in s[n]], "| two without pairs against base", [round(f(z), 1) for z in (t.V_two_nopair - t.V_base)[n]])
    V.line("C_log against C_td", (t.C_log - t.C_td)[lambda x: x.abs() > 1e-9])
    V.line("log link: ours minus CatBoost's", ((t.V_log - t.V_base) - (t.C_log - t.C_td))[lambda x: x.abs() > 1e-9])
    V.line("V_base against C_td", t.V_base - t.C_td)
    print("passed on to the confirmation:", [a for a, ok in passed.items() if ok])


if __name__ == "__main__":
    main()
