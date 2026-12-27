"""Paired benchmark runner executed inside a private Kaggle CPU kernel.

Every arm sees the same rows, the same split and the same early-stopping rule,
so arms are compared per (dataset, split). A job list is processed by worker
processes with one thread each; each finished cell is appended to a JSONL file.
"""
from __future__ import annotations

import contextlib
import functools
import json
import os
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

DATA = Path("/kaggle/input")
WORK = Path("/kaggle/working")
MAX_TRAIN, MAX_EVAL = 10000, 5000
ROUNDS, PATIENCE = 3000, 100


def load(name):
    path = next(DATA.rglob(f"{name}.npz"))
    z = np.load(path)
    return z["X"], z["y"], z["cat"].astype(bool)


def split(n, y, task, seed):
    """60/20/20 with capped blocks, stratified for classification."""
    from sklearn.model_selection import train_test_split

    strat = y if task != "regression" else None
    tr, rest = train_test_split(np.arange(n), train_size=0.6, random_state=seed, stratify=strat)
    va, te = train_test_split(rest, train_size=0.5, random_state=seed + 1000, stratify=None if strat is None else y[rest])
    rng = np.random.default_rng(seed)
    cap = lambda ix, m: ix if len(ix) <= m else rng.choice(ix, m, replace=False)  # noqa: E731
    return cap(tr, MAX_TRAIN), cap(va, MAX_EVAL), cap(te, MAX_EVAL)


def score(task, y, raw):
    """Primary loss (lower is better) plus a secondary metric, from raw scores."""
    if task == "regression":
        e = raw[:, 0] - y
        return float(np.sqrt(np.mean(e**2))), float(1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2))
    if task == "binary":
        from sklearn.metrics import roc_auc_score

        z = raw[:, 0]
        return float(np.mean(np.logaddexp(0, z) - y * z)), float(roc_auc_score(y, z))
    m = raw.max(1, keepdims=True)
    lp = raw - m - np.log(np.exp(raw - m).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y.astype(int)].mean()), float((raw.argmax(1) == y).mean())


# --------------------------------------------------------------------- rivals
def _frame(X, cat):
    import pandas as pd

    df = pd.DataFrame({f"f{j}": X[:, j] for j in range(X.shape[1])})
    for j in np.flatnonzero(cat):
        codes = np.where(np.isnan(X[:, j]), -1, X[:, j]).astype(np.int64)
        df[f"f{j}"] = pd.Categorical.from_codes(codes, categories=np.arange(max(codes.max(), 0) + 1))
    return df


def fit_lightgbm(X, y, cat, ntr, nva, task, k, seed, p):
    import lightgbm as lgb

    c = np.flatnonzero(cat).tolist()
    p = dict(p)
    rounds, patience = p.pop("rounds", ROUNDS), p.pop("patience", PATIENCE)
    par = {"objective": {"regression": "l2", "binary": "binary", "multiclass": "multiclass"}[task],
           "metric": {"regression": "rmse", "binary": "binary_logloss", "multiclass": "multi_logloss"}[task],
           "num_threads": 1, "verbosity": -1, "seed": seed, "learning_rate": 0.05, **p}
    if task == "multiclass":
        par["num_class"] = k
    Xi = np.where(np.isnan(X) & cat, -1, X)
    tr = lgb.Dataset(Xi[:ntr], y[:ntr], categorical_feature=c, params={"max_bin": par.pop("max_bin", 255), "verbosity": -1})
    va = lgb.Dataset(Xi[ntr:ntr + nva], y[ntr:ntr + nva], reference=tr, categorical_feature=c)
    m = lgb.train(par, tr, rounds, valid_sets=[va], callbacks=[lgb.early_stopping(patience, verbose=False)])
    return np.asarray(m.predict(Xi[ntr:], raw_score=True)).reshape(len(X) - ntr, -1), m.best_iteration


def fit_xgboost(X, y, cat, ntr, nva, task, k, seed, p):
    import xgboost as xgb

    df = _frame(X, cat)
    par = {"objective": {"regression": "reg:squarederror", "binary": "binary:logistic", "multiclass": "multi:softprob"}[task],
           "eval_metric": {"regression": "rmse", "binary": "logloss", "multiclass": "mlogloss"}[task],
           "nthread": 1, "verbosity": 0, "seed": seed, "tree_method": "hist", "eta": 0.05, **p}
    if task == "multiclass":
        par["num_class"] = k
    mk = lambda a, b: xgb.DMatrix(df.iloc[a:b], y[a:b], enable_categorical=True, nthread=1)  # noqa: E731
    m = xgb.train(par, mk(0, ntr), ROUNDS, evals=[(mk(ntr, ntr + nva), "v")], early_stopping_rounds=PATIENCE, verbose_eval=False)
    raw = m.predict(mk(ntr, len(X)), output_margin=True, iteration_range=(0, m.best_iteration + 1))
    return raw.reshape(len(X) - ntr, -1), m.best_iteration + 1


def fit_catboost(X, y, cat, ntr, nva, task, k, seed, p):
    import catboost as cb
    import pandas as pd

    c = np.flatnonzero(cat).tolist()
    df = pd.DataFrame({f"f{j}": X[:, j] for j in range(X.shape[1])})
    for j in c:
        df[f"f{j}"] = np.where(np.isnan(X[:, j]), "nan", X[:, j].astype(str))
    par = {"loss_function": {"regression": "RMSE", "binary": "Logloss", "multiclass": "MultiClass"}[task],
           "iterations": ROUNDS, "learning_rate": 0.05, "random_seed": seed, "thread_count": 1, "verbose": False,
           "allow_writing_files": False, "od_type": "Iter", "od_wait": PATIENCE, "use_best_model": True, **p}
    m = cb.CatBoost(par)
    m.fit(cb.Pool(df.iloc[:ntr], y[:ntr], cat_features=c), eval_set=cb.Pool(df.iloc[ntr:ntr + nva], y[ntr:ntr + nva], cat_features=c))
    raw = np.asarray(m.predict(cb.Pool(df.iloc[ntr:], cat_features=c), prediction_type="RawFormulaVal"))
    it = m.get_best_iteration() + 1 if par["use_best_model"] else m.tree_count_
    return raw.reshape(len(X) - ntr, -1), it


@contextlib.contextmanager
def _shrunken_level():
    """Shrink the level of linear leaves like that of constant leaves (the library does so for censored times only)."""
    from repleafgbm.core.leaf_models import EmbeddedLinearLeafModel as leaf

    before, leaf.small_hessians = leaf.small_hessians, True
    try:
        yield
    finally:
        leaf.small_hessians = before


def fit_repleaf(X, y, cat, ntr, nva, task, k, seed, p):
    """The library itself (not the research trainer), with its own early stopping."""
    from repleafgbm import RepLeafClassifier, RepLeafRegressor

    df = _frame(X, cat)
    cls = RepLeafRegressor if task == "regression" else RepLeafClassifier
    rule, p = contextlib.nullcontext, dict(p)
    if p.pop("lgb_rule", False):  # LightGBM's rule for categories exists for the NumPy scan only
        from cat_rule import lightgbm_rule as rule
        p["split_backend"] = "numpy"
    if "few_levels" in p:  # likewise
        from cat_rule import few_levels
        rule = functools.partial(few_levels, p.pop("few_levels"))
        p["split_backend"] = "numpy"
    if p.pop("shrunken_level", False) and task != "regression":
        rule = _shrunken_level
    if task == "multiclass":
        p.pop("linear_steps", None)  # the library has no lines for several classes
    if cat.all():  # linear leaves need a numeric column, so a user would pick constant leaves here
        p = {**p, "leaf_model": "constant"}
    m = cls(**{"n_estimators": ROUNDS, "learning_rate": 0.05, "early_stopping_rounds": PATIENCE, "random_state": seed, **p})
    yy = y if task == "regression" else y.astype(np.int64)
    with rule():
        m.fit(df.iloc[:ntr], yy[:ntr], eval_set=[(df.iloc[ntr:ntr + nva], yy[ntr:ntr + nva])])
    it = m.best_iteration_ if m.best_iteration_ is not None else m.n_estimators
    return np.asarray(m._predict_raw(df.iloc[ntr:])).reshape(len(X) - ntr, -1), it


RIVALS = {"lightgbm": fit_lightgbm, "xgboost": fit_xgboost, "catboost": fit_catboost, "repleaf": fit_repleaf}
_DLL = None


def static_pairs(X, y, cat, ntr, nva, task, k, seed, q, top, ops):
    """Append fixed pair columns of the ``top`` numeric columns ranked by a 25-round probe."""
    import lab

    r = lab.fit(_DLL, X, y, cat, ntr, nva, task, n_classes=k, **{**q, "seed": seed, "rounds": 25, "patience": 99, "ob_num": 0, "ob_cats": 0})
    num = [f for f in np.argsort(-r["importance"]) if not cat[f] and r["importance"][f] > 0][:top]
    new = []
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            new += [X[:, a] - X[:, b]] if "d" in ops else []
            new += [X[:, a] * X[:, b]] if "p" in ops else []
            if "r" in ops:
                new += [np.divide(X[:, a], X[:, b], out=np.full(len(X), np.nan), where=np.abs(X[:, b]) > 1e-12)]
    if not new:
        return X, cat
    return np.column_stack([X, *new]), np.concatenate([cat, np.zeros(len(new), bool)])


def fit_lab(X, y, cat, ntr, nva, task, k, seed, p):
    global _DLL
    import ctypes

    import lab

    if _DLL is None:
        _DLL = ctypes.CDLL(str(WORK / "build" / "liblab.so"))
    bags, raws, its = int(p.get("n_bags", 1)), [], []
    q = {a: b for a, b in p.items() if a not in ("n_bags", "static_top", "static_ops")}
    if p.get("static_top"):
        X, cat = static_pairs(X, y, cat, ntr, nva, task, k, seed, q, int(p["static_top"]), p.get("static_ops", "dp"))
    for b in range(bags):
        r = lab.fit(_DLL, X, y, cat, ntr, nva, task, n_classes=k, seed=seed + 100 * b,
                    **{"rounds": ROUNDS, "patience": PATIENCE, **q})
        raws.append(r["raw"])
        its.append(r["best_round"])
    curve = r["curve"][: r["rounds"]]
    extra = dict(curve=[round(float(c), 6) for c in curve[24::25]], leaves=round(r["leaves"], 1), pair_share=round(r["oblique_share"], 3))
    extra["split_counts"] = r["split_counts"]
    if q.get("cat_trust", 0) > 0:
        extra["cat_state"], extra["crosses"] = r["cat_state"], [list(map(int, m)) for m in r["crosses"]]
    if q.get("node_line", 0) > 0 or q.get("ob_honest", 0):
        extra |= dict(node_lines=round(r["node_lines"], 2), refused=round(r["refused"], 3))
    if q.get("dev_price", -1) >= 0:
        extra["own_share"] = round(r["own_share"], 3)
        extra["linear_rounds"], extra["refused"] = int(r["linear_rounds"]), round(r["refused"], 3)
        extra["stalls"] = r["stalls"]
        extra["gen_scale"], extra["gen_leaves"], extra["glm_kept"] = (round(r[k], 3) for k in ("gen_scale", "gen_leaves", "glm_kept"))
        extra |= {q: round(r[q], 2) for q in ("node_lines", "slope_lines", "slope_splits")}
        extra["bent"], extra["sharp"], extra["gone"] = (round(r[k], 3) for k in ("bent", "sharp", "gone"))
    if q.get("mix"):
        extra["shapes"] = [round(s, 3) for s in r["shapes"]]
    return np.mean(raws, 0), int(np.mean(its)), extra


_FITS = {}  # fits of the current cell, so arms that combine others cost nothing extra


def blend_weights(task, y, raws, steps=100):
    """Non-negative weights summing to one, chosen greedily with replacement on the given rows."""
    w, total = np.zeros(len(raws)), 0.0
    for i in range(1, steps + 1):
        losses = [score(task, y, (total + r) / i)[0] for r in raws]
        b = int(np.argmin(losses))
        w[b] += 1
        total = total + raws[b]
    return w / steps


def fit_team(X, y, cat, ntr, nva, task, k, seed, p):
    """Combine separately trained models: ``race`` keeps the best on validation, ``mean`` and ``weights`` blend."""
    raws, its = [], []
    for member in p["members"]:
        key = json.dumps([member, seed], sort_keys=True)
        if key not in _FITS:
            family, params = member
            raw, it, *_ = RIVALS.get(family, fit_lab)(X, y, cat, ntr, nva, task, k, seed, resolve(params, task))
            _FITS[key] = raw, it
        raws.append(_FITS[key][0])
        its.append(_FITS[key][1])
    yv = y[ntr:ntr + nva]
    if p["how"] == "race":
        w = np.eye(len(raws))[int(np.argmin([score(task, yv, r[:nva])[0] for r in raws]))]
    elif p["how"] == "mean":
        w = np.full(len(raws), 1 / len(raws))
    else:
        w = blend_weights(task, yv, [r[:nva] for r in raws])
    return sum(a * r for a, r in zip(w, raws)), int(np.dot(w, its)), dict(weights=[round(float(a), 3) for a in w])


def member_fit(X, y, cat, ntr, nva, task, k, seed, member, tag=None):
    """Fit ``[family, params]``; a model fitted before in this cell comes from the store. ``tag`` names rows or labels that differ from the cell's own."""
    key = json.dumps([member, seed] + ([tag] if tag else []), sort_keys=True)
    if key not in _FITS:
        family, params = member
        raw, it, *_ = RIVALS.get(family, fit_lab)(X, y, cat, ntr, nva, task, k, seed, resolve(params, task))
        _FITS[key] = raw, it
    return _FITS[key]


def parts(rows, y, task, n_parts, seed):
    """Split row numbers into ``n_parts`` blocks of equal size, stratified for classes."""
    r = np.random.default_rng(seed + 31)
    rows = r.permutation(rows)
    if task != "regression":
        rows = rows[np.argsort(y[rows], kind="stable")]
    return [np.sort(rows[q::n_parts]) for q in range(n_parts)]


def fit_bag(X, y, cat, ntr, nva, task, k, seed, p):
    """Average ``k`` models with seeds ``seed + 100 b``; member b uses ``members[b % len]``.

    ``rotate``: member 0 is the plain model. Every other member holds out one block of the training rows, stops on it, and trains on the rest and on
    the validation rows, so all labelled rows are used and every member still trains on about as many rows as before.
    """
    n, bags, members = len(y), int(p["k"]), p["members"]
    blocks = parts(np.arange(ntr), y, task, bags - 1, seed) if p.get("rotate") else []
    tests, its = [], []
    for b in range(bags):
        member, s = members[b % len(members)], seed + 100 * b
        if b and blocks:
            held = blocks[b - 1]
            ix = np.concatenate([np.setdiff1d(np.arange(ntr + nva), held), held, np.arange(ntr + nva, n)])
            raw, it = member_fit(X[ix], y[ix], cat, ntr + nva - len(held), len(held), task, k, s, member, f"block {b} of {bags - 1}, {seed}")
            raw = np.vstack([np.full((nva, raw.shape[1]), np.nan), raw[len(held):]])
        else:
            raw, it = member_fit(X, y, cat, ntr, nva, task, k, s, member)
        tests.append(raw)
        its.append(it)
    # Validation rows are training rows for the rotated members, so only the plain model may be scored on them.
    valid = tests[0][:nva] if blocks else np.mean([r[:nva] for r in tests], 0)
    return np.vstack([valid, np.mean([r[nva:] for r in tests], 0)]), int(np.mean(its)), dict(member_rounds=[int(i) for i in its])


def fit_refit(X, y, cat, ntr, nva, task, k, seed, p):
    """One model on training and validation rows together, ``stretch`` times the rounds the plain model stopped at."""
    first, it = member_fit(X, y, cat, ntr, nva, task, k, seed, p["member"])
    family, params = p["member"]
    rounds = max(int(round(p["stretch"] * it)), 1)
    names = {"catboost": ("iterations", "od_wait"), "repleaf": ("n_estimators", "early_stopping_rounds")}.get(family, ("rounds", "patience"))
    stop = dict(zip(names, (rounds, rounds + 1)))
    # Even copies of training rows can prefer an earlier round. Only override the refit.
    if p.get("keep_last"):
        stop.update({"lab": dict(keep_last=1), "catboost": dict(use_best_model=False),
                     "repleaf": dict(early_stopping_rounds=None)}[family])
    ix = np.concatenate([np.arange(ntr + nva), np.arange(ntr, len(y))])
    raw, last = member_fit(X[ix], y[ix], cat, ntr + nva, nva, task, k, seed, [family, {**params, **stop}], "refit")
    return np.vstack([first[:nva], raw[nva:]]), last, dict(asked=rounds)


def fit_log(X, y, cat, ntr, nva, task, k, seed, p):
    """The member on log(y) if the training target is positive; scaled back by the factor that fits the validation rows best."""
    if task != "regression" or not y[:ntr].min() > 0:
        return (*member_fit(X, y, cat, ntr, nva, task, k, seed, p["member"]), dict(log=False))
    lo, hi = np.log(y[:ntr].min()), np.log(y[:ntr].max())
    raw, it = member_fit(X, np.log(np.maximum(y, y[:ntr].min())), cat, ntr, nva, task, k, seed, p["member"], "log")
    m, yv = np.exp(raw.clip(lo - 0.5, hi + 0.5)), y[ntr:ntr + nva]
    return m * float((m[:nva, 0] @ yv) / (m[:nva, 0] @ m[:nva, 0])), it, dict(log=True)


def draw(space, rng):
    """One random setting: ``(kind, low, high)`` is a range, any other list a choice, everything else fixed."""
    out = {}
    for k, v in space.items():
        if not isinstance(v, (list, tuple)):
            out[k] = v
        elif v[0] not in ("uni", "log", "int", "logint"):
            out[k] = v[int(rng.integers(len(v)))]
        else:
            kind, lo, hi = v
            if kind == "uni":
                out[k] = float(rng.uniform(lo, hi))
            elif kind == "log":
                out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            elif kind == "int":
                out[k] = int(rng.integers(lo, hi + 1))
            else:  # logint
                out[k] = int(np.clip(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))), lo, hi))
    return out


def fit_search(X, y, cat, ntr, nva, task, k, seed, p):
    """CatBoost (or another ``family``), the best of ``n`` settings on validation. The draws depend on the table and the split (``key``).

    ``then``: "" keeps that model, "half" trains the setting again at half its rate, "refit" on all labelled rows, "half refit" both;
    "top5" averages the five best models.
    """
    rng = np.random.default_rng(zlib.crc32(p["key"].encode()))
    settings = [resolve(q, task) for q in p["first"]]
    settings += [draw(p["space"], rng) for _ in range(p["n"] - len(settings))]
    family = p.get("family", "catboost")
    limit, wait = ("iterations", "od_wait") if family == "catboost" else ("rounds", "patience")
    long = lambda q, rate, rounds: [family, {**q, "learning_rate": rate, limit: rounds, wait: round(5 / rate)}]  # noqa: E731
    rate = lambda q: q.get("learning_rate", 0.05)  # noqa: E731
    fits = [member_fit(X, y, cat, ntr, nva, task, k, seed, long(q, rate(q), p["rounds"])) for q in settings]
    losses = [score(task, y[ntr:ntr + nva], raw[:nva])[0] for raw, _ in fits]
    b = int(np.argmin(losses))
    q, extra = settings[b], dict(trial=b, rate=round(rate(settings[b]), 4))
    if p["then"] == "top5":
        top = np.argsort(losses, kind="stable")[:5]
        return np.mean([fits[i][0] for i in top], 0), fits[b][1], extra
    member = long(q, rate(q) / 2, 2 * p["rounds"]) if "half" in p["then"] else long(q, rate(q), p["rounds"])
    if "refit" in p["then"]:
        raw, it, more = fit_refit(X, y, cat, ntr, nva, task, k, seed, dict(member=member, stretch=1.2))
        return raw, it, extra | more
    return *member_fit(X, y, cat, ntr, nva, task, k, seed, member), extra


def fit_choose(X, y, cat, ntr, nva, task, k, seed, p):
    """The best of a fixed list of ``members`` on validation; its partner in ``then`` is fitted again on all labelled rows."""
    fits = [member_fit(X, y, cat, ntr, nva, task, k, seed, m) for m in p["members"]]
    b = int(np.argmin([score(task, y[ntr:ntr + nva], raw[:nva])[0] for raw, _ in fits]))
    raw, it, more = fit_refit(X, y, cat, ntr, nva, task, k, seed, dict(member=p["then"][b], stretch=p["stretch"]))
    return raw, it, dict(trial=b) | more


def fit_student(X, y, cat, ntr, nva, task, k, seed, p):
    """Train on ``(1 - share) y + share t``, t = the prediction of a model that did not see the row. ``share=None`` returns the mean of those teachers."""
    if task == "multiclass":
        raise ValueError("soft labels are not defined for several classes")
    n, folds, inv = len(y), int(p["folds"]), (lambda r: r) if task == "regression" else (lambda r: 1 / (1 + np.exp(-r)))
    soft, teachers = np.array(y, dtype=np.float64), []
    for q, held in enumerate(parts(np.arange(ntr), y, task, folds, seed)):
        keep = np.setdiff1d(np.arange(ntr), held)
        ix = np.concatenate([keep, np.arange(ntr, ntr + nva), held, np.arange(ntr + nva, n)])
        hidden = y[ix].copy()
        hidden[len(keep) + nva:] = np.nan
        raw, _ = member_fit(X[ix], hidden, cat, len(keep), nva, task, k, seed, p["member"], f"teacher {q} of {folds}")
        soft[held] = inv(raw[nva:nva + len(held), 0])
        teachers.append(np.vstack([raw[:nva], raw[nva + len(held):]]))
    if p["share"] is None:
        return np.mean(teachers, 0), 0, {}
    target = y.astype(np.float64).copy()
    target[:ntr] = (1 - p["share"]) * target[:ntr] + p["share"] * soft[:ntr]
    raw, it = member_fit(X, target, cat, ntr, nva, task, k, seed, p["member"], f"student {p['share']} of {folds}")
    return raw, it, {}


WRAPPERS = {"team": fit_team, "bag": fit_bag, "refit": fit_refit, "student": fit_student, "log": fit_log, "search": fit_search, "choose": fit_choose}


def resolve(params, task):
    """Arm parameters may hold per-task overrides under ``@regression`` / ``@class``."""
    p = {a: b for a, b in params.items() if not a.startswith("@")}
    p.update(params.get("@regression" if task == "regression" else "@class", {}))
    return p


def of_cell(x, key):
    """Replace every ``{"@cells": {...}}`` by its entry for this cell (dataset/seed), and ``"@key"`` by the name of the cell."""
    if x == "@key":
        return key
    if isinstance(x, dict):
        return x["@cells"][key] if "@cells" in x else {a: of_cell(b, key) for a, b in x.items()}
    return [of_cell(v, key) for v in x] if isinstance(x, list) else x


def touches(params, task, X, cat, ntr):
    """Whether an arm can differ from the first arm of its screen on this table: ``@only`` names what its switch needs."""
    need = params.get("@only")
    if need in ("cat", "two", "many"):
        size = [np.unique(v[~np.isnan(v)]).size if need == "two" else np.nanmax(np.r_[-1, v]) for v in X[:ntr, np.flatnonzero(cat)].T]
        return bool(size) and (need == "cat" or any(s <= 2 for s in size) if need != "many" else any(s >= 250 for s in size))
    return {None: True, "class": task != "regression", "multiclass": task == "multiclass", "missing": bool(np.isnan(X[:, ~cat.astype(bool)]).any())}[need]


def cell(job):
    name, task, seed, arms = job
    out = []
    shuffled = any(p.get("cat_shuffle") for _, _, p in arms)
    try:
        X, y, cat = load(name)
        if shuffled:
            # Original level count, before split caps and relabelling.
            many = any(np.unique(c[~np.isnan(c)]).size >= 250 for c in X[:, cat.astype(bool)].T)
        tr, va, te = split(len(y), y, task, seed)
        ix = np.concatenate([tr, va, te])
        X, y = X[ix], y[ix]
        if any(p.get("@relabel") for _, _, p in arms):  # codes in the order of the rows are a hint; no arm gets it
            import lab

            X = lab.shuffle_codes(X, cat, seed)
        _FITS.clear()
        k = int(y.max()) + 1 if task == "multiclass" else 1
        ntr, nva = len(tr), len(va)
        guess = float(np.std(y[ntr + nva:])) if task == "regression" else float(np.log(max(2, k)))
    except Exception:
        return [dict(dataset=name, seed=seed, arm="*", error=traceback.format_exc()[-400:])]
    for arm, family, params in arms:
        t, params = time.time(), of_cell(params, f"{name}/{seed}")
        rec = dict(dataset=name, task=task, seed=seed, arm=arm, n=ntr, d=X.shape[1])
        if shuffled:
            rec["many"] = many
        if out and "test" in out[0] and not touches(params, task, X, cat, ntr):  # the same model as the first arm: copy its numbers
            out.append({**out[0], "arm": arm, "sec": 0.0, "copied": True})
            continue
        try:
            fn = WRAPPERS.get(family) or RIVALS.get(family, fit_lab)
            raw, it, *extra = fn(X, y, cat, ntr, nva, task, k, seed, resolve(params, task))
            _FITS[json.dumps([[family, params], seed], sort_keys=True)] = raw, it
            v, _ = score(task, y[ntr:ntr + nva], raw[:nva])
            s, s2 = score(task, y[ntr + nva:], raw[nva:])
            rec.update(valid=v, test=s, test2=s2, guess=guess, rounds=int(it), sec=round(time.time() - t, 2), **(extra[0] if extra else {}))
        except KeyboardInterrupt:
            raise
        except BaseException:  # a panic in native code is no Exception and cannot travel to the parent
            rec["error"] = traceback.format_exc()[-400:]
        out.append(rec)
    return out


def alone(job):
    """Run one cell in a process of its own, so that a crash costs this cell only."""
    with ProcessPoolExecutor(1) as ex:
        try:
            return ex.submit(cell, job).result()
        except BrokenProcessPool:
            return [dict(dataset=job[0], seed=job[2], arm="*", error="the worker process died")]


def run(datasets, seeds, arms, budget_sec, workers=4, tag="results", parent=None, stop_sec=41400):
    """Process (dataset, seed) cells until done or out of budget; resumable by key.

    No cell starts after ``budget_sec``. Cells still running at ``stop_sec`` are given up and left for
    the next run: Kaggle ends a session after 12 hours, and the records of the finished cells with it.
    """
    path = WORK / f"{tag}.jsonl"
    # A resumed kernel copies the parent's records verbatim and only runs what is missing.
    kept, names = {}, {a[0] for a in arms}
    # Kaggle does not mount the output of a kernel that failed, so the records also travel in ``parent``.
    for old in [*sorted(DATA.rglob(f"{tag}.jsonl")), *([Path(parent) / f"{tag}.jsonl"] if parent else [])]:
        for line in old.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                kept.setdefault((r["dataset"], r["seed"]), {})[r["arm"]] = line
    kept = {u: v for u, v in kept.items() if set(v) == names}
    path.write_text("".join(line + "\n" for v in kept.values() for line in v.values()))
    jobs = [(n, t, s, arms) for s in seeds for n, t in datasets if (n, s) not in kept]
    start = time.time()
    done = errors = 0
    ex = ProcessPoolExecutor(workers)
    with path.open("a") as fh:
        todo, live = jobs[::-1], {}
        while live or (todo and time.time() - start < budget_sec):
            while todo and len(live) < workers and time.time() - start < budget_sec:
                try:
                    live[ex.submit(cell, todo[-1])] = todo[-1]
                    todo.pop()
                except BrokenProcessPool:  # a worker died before its result was asked for
                    if live:
                        break  # the results below say so too, and the lost cells are repeated there
                    ex = ProcessPoolExecutor(workers)
            try:
                f = next(as_completed(live, timeout=max(0, start + stop_sec - time.time())))
            except TimeoutError:
                print("given up for lack of time:", [(j[0], j[2]) for j in live.values()], flush=True)
                for p in list(ex._processes.values()):
                    p.kill()
                break
            first = live.pop(f)
            try:
                results = [f.result()]
            except BrokenProcessPool:  # one worker died and took the pool along: repeat the lost cells one by one
                lost, live = [first, *live.values()], {}
                ex.shutdown(wait=False)
                ex = ProcessPoolExecutor(workers)
                results = map(alone, lost)
            for rows in results:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
                    errors += "error" in r
                fh.flush()
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    print(f"{time.time() - start:7.0f}s cells {done}/{len(jobs)} errors {errors}", flush=True)
    ex.shutdown()
    summary = dict(cells=len(jobs), done=done, errors=errors, complete=done == len(jobs), sec=round(time.time() - start))
    (WORK / f"{tag}.summary.json").write_text(json.dumps(summary))
    print(summary, "kept", len(kept))
