"""Rules of svr/svt: python verdict_repeat.py results_svf.jsonl results_svt.jsonl

Compares every fold of the repeated arms with svf. If some differ by more than 1e-6, the tables of
svf are computed again with the repeated arms in the place of the old ones.
"""
import json
import sys
from pathlib import Path

import numpy as np
from arms_repeat import ARMS
from verdict_final import LIBRARY, decide, load, read

SCORES = ("ibs", "ibs_own", "c", "uno", "nll")
REPEATED = [a for a, *_ in ARMS]


def records(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    out = {(r["dataset"], r["seed"], r["arm"]): r for r in rows}
    if len(out) != len(rows) or any("error" in r for r in rows):
        raise ValueError(f"duplicate or errored record in {path}")
    return out


def main(old_path, new_path, merged_path=None):
    old, new = records(old_path), records(new_path)
    want = {k for k in old if k[2] in REPEATED}
    if set(new) != want:
        raise ValueError(f"expected {len(want)} records, got {len(new)}")
    same = 0
    for key in sorted(want):
        a, b = old[key]["folds"], new[key]["folds"]
        if len(a) != len(b) or any("failed" in f for f in b):
            raise ValueError(f"incomplete or failed folds: {key}")
        gap = {s: max(abs(x[s] - y[s]) for x, y in zip(a, b)) for s in SCORES}
        rounds = [(x["rounds"], y["rounds"]) for x, y in zip(a, b)]
        if max(gap.values()) <= 1e-6:
            same += 1
        else:
            print(*key, {s: round(v, 6) for s, v in gap.items()}, "rounds", rounds)
    print(f"{same} of {len(want)} records are those of svf within 1e-6")
    if same == len(want):
        print("1: the guide stays as it is")
        return
    print("2: the guide gets the numbers below")
    merged = Path(merged_path or "merged.jsonl")
    merged.write_text("".join(json.dumps(r) + "\n" for r in {**old, **new}.values()))
    d = load([merged])
    t = read(d)
    print(t.drop(columns=["beats", "worse"]).round(5).to_string(na_rep="-"))
    print(*decide(t), sep="\n")
    seconds = d[d.arm.isin(LIBRARY)].groupby("arm").sec.mean() / 3
    print(np.round(seconds, 2).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
