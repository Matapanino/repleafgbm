"""python3 verdict_df1.py a FILE... or python3 verdict_df1.py b CANDIDATE FILE..."""

import json
import sys
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd
from arms_df1 import ARMS
from scipy.stats import wilcoxon

CANDIDATES = [a for a, model, _ in ARMS if model == "repleaf" and a != "shipped"]
KEY = ["dataset", "seed"]


def read(d, candidate):
    """Check the entire run before printing any comparisons."""
    if candidate is None:
        files, size, seeds = ["splits", "dev2"], 72, (21, 22)
        arms = [a for a, _, _ in ARMS]
    elif candidate in CANDIDATES:
        files, size, seeds = ["dev3_final"], 91, (2, 3)
        arms = ["shipped", candidate, "C_default"]
    else:
        raise ValueError("unknown candidate")
    info = pd.DataFrame(
        r
        for file in files
        for r in json.loads(Path(__file__).with_name(file + ".json").read_text())
        if r["role"] == "dev"
    ).set_index("name")
    if len(info) != size or not info.index.is_unique:
        raise ValueError("unexpected table lists")
    if "error" in d and d.error.notna().any():
        raise ValueError("failed fits")
    want = {(n, s, a) for n in info.index for s in seeds for a in arms}
    have = set(d[[*KEY, "arm"]].itertuples(index=False, name=None))
    if want != have or len(d) != len(want):
        raise ValueError(
            f"{len(want - have)} missing, {len(have - want)} extra, {len(d) - len(have)} double"
        )
    if not (d.dataset.map(info.task) == d.task).all():
        raise ValueError("invalid task")
    numbers = d[["test", "guess", "sec"]]
    if any(dtype.kind not in "iuf" for dtype in numbers.dtypes):
        raise ValueError("expected numeric losses and times")
    values = numbers.to_numpy()
    if not (np.isfinite(values) & (values >= [0, np.nextafter(0, 1), np.nextafter(0, 1)])).all():  # a perfect fit is allowed
        raise ValueError("invalid loss or time")
    if (d.groupby(KEY).guess.nunique() != 1).any():
        raise ValueError("inconsistent guess")
    loss = d.test + 0.01 * d.guess
    times = d.pivot(index=KEY, columns="arm", values="sec").groupby(level=0).sum()
    if not np.isfinite(loss).all() or not np.isfinite(times.to_numpy()).all():
        raise ValueError("invalid floored loss or total time")
    return np.log(d.assign(loss=loss).pivot(index=KEY, columns="arm", values="loss")), times, info


def summary(base, v):
    p = wilcoxon(v).pvalue if v.any() else 1.0
    print(
        f"  vs {base} mean {v.mean():+.6g} median {v.median():+.6g}"
        f" p {p:.6g} wins {(v < 0).sum()}/{len(v)}"
    )
    return p


def confirm(x, tasks, p):
    v = x.groupby(level=0).mean()
    checks = [("mean", v.mean(), 0), ("median", v.median(), 0), ("p", p, 0.05)]
    checks.extend((f"split {s}", m, 0) for s, m in x.groupby(level=1).mean().items())
    good = True
    for name, value, limit in checks:
        print(f"  {name} {value:+.6g} < {limit}: {value < limit}")
        good &= value < limit
    for task, m in v.groupby(tasks).mean().items():
        print(f"  task={task} mean {m:+.6g} <= 0: {m <= 0}")
        good &= m <= 0
    print("PROPOSED:", "yes" if good else "no")


def report(d, candidate=None):
    """Select on a or confirm the named candidate on b."""
    logs, times, info = read(d, candidate)
    allowed = []
    print("Mean and median log loss differences, negative is better")
    for a in [candidate] if candidate else CANDIDATES:
        print(a)
        x = logs[a] - logs.shipped
        v = x.groupby(level=0).mean()
        p = summary("shipped", v)
        summary("C_default (description)", (logs[a] - logs.C_default).groupby(level=0).mean())
        if candidate:
            return confirm(x, info.task, p)
        ratios = [fsum(np.log(times[a] / times[b])) / len(times) for b in ("C_default", "shipped")]
        ok = ratios[0] <= 0 and v.mean() < 0
        print(
            f"  time/C_default {np.exp(ratios[0]):.6g}"
            f" time/shipped {np.exp(ratios[1]):.6g} allowed: {ok}"
        )
        if ok:
            allowed.append((v.mean(), ratios[0], a))
        for label, groups in [("task", info.task), ("categories", info.n_cat > 0)]:
            for key, z in v.groupby(groups):
                print(f"  {label}={key} n={len(z)} mean {z.mean():+.6g} median {z.median():+.6g}")
    chosen = "none"
    if allowed:
        limit = min(allowed)[0] + np.log1p(0.005)
        _, _, chosen = min((t, m, a) for m, t, a in allowed if m <= limit)
    print("CHOSEN:", chosen)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["a"] and len(args) >= 2:
        candidate, files = None, args[1:]
    elif args[:1] == ["b"] and len(args) >= 3:
        candidate, files = args[1], args[2:]
    else:
        sys.exit(__doc__)
    try:
        report(pd.DataFrame([json.loads(line) for path in files for line in open(path)]), candidate)
    except (KeyError, ValueError, TypeError, OSError, OverflowError) as reason:
        sys.exit(f"not read: {reason}")
