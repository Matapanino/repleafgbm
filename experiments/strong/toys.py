"""Shared synthetic worlds, so that ideas are compared on one yardstick before they reach real tables.

    python3 toys.py --arms my_arms.py --base S_full_node --n 400 --seeds 0 4 [--worlds smooth prod]

``my_arms.py`` defines ``ARMS = {"name": {parameter: value}}``; every arm is the base plus these values.
Prints the change of the test loss in percent against the base (negative is better), its standard
error and the number of seeds that improve. Uses the ``lab.py`` and ``lab.cpp`` of the current folder.
Tune on seeds below 100; seeds from 100 on are for the check at the end.
"""
import argparse
import importlib.util
import math
import tempfile
import time

import lab
import numpy as np
from arms_c1 import ARMS as C1
from arms_e1 import ARMS as E1

D, NVAL, NTEST = 12, 250, 1500
W6 = np.array([1, -0.8, 0.6, 0.4, -0.3, 0.2])
sig = lambda z: 1 / (1 + np.exp(-z))


def world(kind, n, r):
    """Return X, y, categorical flags and task; the noise is 0.7 unless the name says otherwise."""
    X = r.normal(size=(n, D))
    cat = np.zeros(D, np.uint8)
    e = 0.7 * r.normal(size=n)
    line = X[:, :6] @ W6
    rule = 1.5 * (X[:, 6] > 0.3) * (X[:, 0] > 0) - (X[:, 7] < -1)
    smooth = np.sin(1.5 * X[:, 0]) + np.tanh(2 * X[:, 1]) + 0.4 * X[:, 2] ** 2
    region = np.where(X[:, 6] > 0, 1 + 1.5 * X[:, 0], -X[:, 0]) + np.where(X[:, 7] > 0.5, X[:, 1], 0)
    task = "regression"
    if kind == "line": y = line + e
    elif kind == "mixed": y = line + rule + e
    elif kind == "region": y = region + e
    elif kind == "flip": y = X[:, 0] * np.where(X[:, 6] > 0, 1.0, -1.0) + 0.6 * X[:, 2] + e
    elif kind == "smooth": y = smooth + e
    elif kind == "hinge": y = np.maximum(X[:, 0] - 0.3, 0) * 1.5 - np.maximum(-X[:, 1] - 0.5, 0) * 1.5 + 0.8 * np.abs(X[:, 2]) + e
    elif kind == "prod": y = X[:, 0] * X[:, 1] - 0.8 * X[:, 2] * X[:, 3] + 0.5 * X[:, 4] + e
    elif kind == "ratio": X = np.exp(0.6 * X); y = 1.2 * X[:, 0] / X[:, 1] - 0.8 * X[:, 2] / X[:, 3] + e
    elif kind == "steps": y = 2 * rule + 1.0 * (X[:, 1] > 0.5) - 0.8 * (X[:, 2] < -0.4) + e
    elif kind == "copies": B = r.normal(size=(n, 4)); X = np.repeat(B, 3, axis=1) + 0.25 * X; y = 3 * (X[:, 0] - X[:, 1]) - 2 * (X[:, 3] - X[:, 5]) + np.sin(2 * B[:, 2]) + e
    elif kind == "skew": y = X[:, :4] @ [1, -0.8, 0.5, 0.3] + (X[:, 7] > 0.5) + e; X = np.exp(X)
    elif kind == "heavy": X = r.standard_t(2, size=(n, D)); y = np.clip(X[:, 0], -2, 2) - 0.7 * np.clip(X[:, 1], -2, 2) + (X[:, 6] > 0.3) + e
    elif kind == "outliers": y = line + rule + 0.5 * r.standard_t(2, size=n)
    elif kind == "clean": y = np.sin(2 * X[:, 0]) + X[:, 1] * (X[:, 2] > 0) + (X[:, 3] > 0.5) + 0.02 * e  # almost no noise
    elif kind == "map": X[:, :2] = r.uniform(size=(n, 2)); c = np.floor(4 * X[:, :2]).astype(int); y = 1.5 * np.sin(12.9 * c[:, 0] + 78.2 * c[:, 1]) + 0.5 * X[:, 2] + e  # jumps between places
    elif kind == "cats": c = r.integers(0, 15, n); X[:, 0] = c; X[:, 1] = r.integers(0, 4, n); cat[:2] = 1; y = np.sin(7.3 * c) + (X[:, 1] == 2) * X[:, 2] + 0.5 * X[:, 3] + e
    elif kind == "missing": y = line + rule + e; X = np.where(r.random((n, D)) < 0.2, np.nan, X)
    elif kind == "noise": y = 0.3 * X[:, 0] + 2 * e  # little to learn
    elif kind == "kin":  # distance of the end of an arm with 8 joints from its base: nothing additive; noise is a tenth of the variance
        X[:, :8] = r.uniform(-np.pi / 2, np.pi / 2, size=(n, 8)); a = np.cumsum(X[:, :8], 1); s = np.hypot(np.cos(a).sum(1), np.sin(a).sum(1)); y = (s - s.mean()) / s.std() + r.normal(size=n) / 3
    elif kind == "b_line": task = "binary"; y = 1.0 * (r.random(n) < sig(line))
    elif kind == "b_mixed": task = "binary"; y = 1.0 * (r.random(n) < sig(1.5 * (smooth + rule - 0.5)))
    elif kind == "b_clean": task = "binary"; y = 1.0 * (r.random(n) < sig(8 * (region + rule - 0.4)))
    elif kind == "b_flips": task = "binary"; y = 1.0 * (line + rule > 0.2); f = r.random(n) < 0.15; y[f] = 1 - y[f]  # wrong labels
    elif kind == "m_mixed": task = "multiclass"; y = np.argmax(np.stack([line, smooth, 2 * rule, X[:, 8]], 1) + r.gumbel(size=(n, 4)), 1).astype(float)
    elif kind in ("b_kin", "m_kin"):  # kin with its target cut at 0, or at -0.7, 0 and 0.7: the same surface and the same noise
        X[:, :8] = r.uniform(-np.pi / 2, np.pi / 2, size=(n, 8)); t = _kin(X) + r.normal(size=n) / 3
        task, y = ("binary", 1.0 * (t > 0)) if kind == "b_kin" else ("multiclass", np.digitize(t, KIN_CUTS).astype(float))
    elif kind == "b_prod": task = "binary"; y = 1.0 * (X[:, 0] * X[:, 1] - 0.8 * X[:, 2] * X[:, 3] + 0.5 * X[:, 4] + e > 0)  # prod cut at 0, the same noise
    elif kind == "m_prod": task = "multiclass"; y = np.argmax(_prod4(X) + r.gumbel(size=(n, 4)), 1).astype(float)  # four classes, each with its own smooth score
    else: raise ValueError(kind)
    return X, y, cat, task


KIN_CUTS = (-0.7, 0.0, 0.7)
_cdf = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / 2 ** 0.5)))


def _kin(X):
    a = np.cumsum(X[:, :8], 1); s = np.hypot(np.cos(a).sum(1), np.sin(a).sum(1))
    return (s - s.mean()) / s.std()


def _prod4(X):
    return 2 * np.stack([X[:, 0] * X[:, 1], -0.8 * X[:, 2] * X[:, 3], 0.5 * X[:, 4], 0 * X[:, 0]], 1)


def floor(kind, X, y, rows):
    """Loss of the true model on ``rows`` (the best possible, up to the draw), where the world has one written down; else nan."""
    line = X[:, :6] @ W6
    rule = 1.5 * (X[:, 6] > 0.3) * (X[:, 0] > 0) - (X[:, 7] < -1)
    smooth = np.sin(1.5 * X[:, 0]) + np.tanh(2 * X[:, 1]) + 0.4 * X[:, 2] ** 2
    region = np.where(X[:, 6] > 0, 1 + 1.5 * X[:, 0], -X[:, 0]) + np.where(X[:, 7] > 0.5, X[:, 1], 0)
    soft = lambda S: np.exp(S - S.max(1, keepdims=True)) / np.exp(S - S.max(1, keepdims=True)).sum(1, keepdims=True)
    if kind in ("kin", "prod", "smooth", "mixed", "steps", "line", "flip", "region"): return 1 / 3 if kind == "kin" else 0.7
    if kind == "b_line": p = sig(line)
    elif kind == "b_mixed": p = sig(1.5 * (smooth + rule - 0.5))
    elif kind == "b_clean": p = sig(8 * (region + rule - 0.4))
    elif kind == "b_flips": p = np.where(line + rule > 0.2, 0.85, 0.15)
    elif kind == "b_kin": p = _cdf(3 * _kin(X))
    elif kind == "b_prod": p = _cdf((X[:, 0] * X[:, 1] - 0.8 * X[:, 2] * X[:, 3] + 0.5 * X[:, 4]) / 0.7)
    elif kind == "m_mixed": p = soft(np.stack([line, smooth, 2 * rule, X[:, 8]], 1))
    elif kind == "m_prod": p = soft(_prod4(X))
    elif kind == "m_kin": c = _cdf(3 * (np.r_[-np.inf, KIN_CUTS, np.inf][None] - _kin(X)[:, None])); p = np.diff(c, axis=1)
    else: return float("nan")
    if p.ndim == 1: p = np.stack([1 - p, p], 1)
    return float(np.mean(-np.log(np.maximum(p[rows, y[rows].astype(int)], 1e-300))))


# a first look in a third of the time: one world per kind of structure
QUICK = ["mixed", "flip", "smooth", "prod", "steps", "map", "b_mixed"]
WORLDS = ["line", "mixed", "region", "flip", "smooth", "hinge", "prod", "ratio", "steps", "copies", "skew", "heavy", "outliers", "clean", "map", "cats", "missing", "noise",
          "b_line", "b_mixed", "b_clean", "b_flips", "m_mixed", "kin",
          "b_kin", "b_prod", "m_kin", "m_prod"]  # new worlds go last: the index seeds the draw
BASES = {k: v for k, f, v in [*C1, *E1] if f == "lab"}


def loss(task, raw, y):
    if task == "regression":
        return np.sqrt(np.mean((raw[:, 0] - y) ** 2))
    if task == "binary":
        return np.mean(np.logaddexp(0, -raw[:, 0] * (2 * y - 1)))
    p = raw - raw.max(1, keepdims=True)
    return np.mean(np.log(np.exp(p).sum(1)) - p[np.arange(len(y)), y.astype(int)])


def run(dll, kind, n, seed, params, rounds=800, patience=50):
    """Test loss, seconds and the fit of one arm on one draw of a world."""
    X, y, cat, task = world(kind, n + NVAL + NTEST, np.random.default_rng([seed, WORLDS.index(kind)]))
    t = time.time()
    f = lab.fit(dll, X, y, cat, n, NVAL, task, n_classes=4 if task == "multiclass" else 1, **{**params, "rounds": rounds, "patience": patience, "seed": seed})
    return loss(task, f["raw"][NVAL:], y[n + NVAL:]), time.time() - t, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True)
    ap.add_argument("--base", default="S_full_node", choices=sorted(BASES))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 4), help="first seed and one past the last")
    ap.add_argument("--worlds", nargs="+", default=WORLDS, choices=WORLDS)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.worlds = QUICK
    spec = importlib.util.spec_from_file_location("toy_arms", a.arms)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = BASES[a.base]
    arms = {"base": base, **{k: {**base, **v} for k, v in mod.ARMS.items()}}
    dll = lab.build(tempfile.mkdtemp(dir="."))
    names = list(mod.ARMS)
    print(f"n={a.n} seeds {a.seeds[0]}..{a.seeds[1] - 1} change of test loss in % against {a.base}")
    print("world".ljust(9), *[k[:18].rjust(18) for k in names])
    everything, sec = [], {k: 0.0 for k in arms}
    for kind in a.worlds:
        E = {k: [] for k in arms}
        for s in range(*a.seeds):
            for k, v in arms.items():
                q, t, _ = run(dll, kind, a.n, s, v)
                E[k].append(np.log(q))
                sec[k] += t
        c = np.array([np.array(E[k]) - np.array(E["base"]) for k in names])
        everything.append(c.mean(1))
        m = c.shape[1]
        print(kind.ljust(9), *[f"{100 * np.expm1(x.mean()):+.1f} ±{100 * x.std(ddof=min(1, m - 1)) / m ** 0.5:.1f} {(x < 0).sum()}/{m}".rjust(18) for x in c], flush=True)
    print("mean".ljust(9), *[f"{100 * np.expm1(x):+.2f}".rjust(18) for x in np.mean(everything, 0)])
    print("time x".ljust(9), *[f"{sec[k] / sec['base']:.1f}".rjust(18) for k in names])


if __name__ == "__main__":
    main()
