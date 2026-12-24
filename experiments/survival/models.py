"""Every model of the comparison behind one call: ``fit(name, p, X, cat, y, ntr, nva, seed) -> risk and curves for the test rows``."""
from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd
import scoring as S
from candidates import AFT, CoxMM, Cure, Frailty, LogLeaf, Offset, TwoHeads, expected_rank, two_head_curves

import repleafgbm.core.booster as booster_module
import repleafgbm.core.multiclass as multiclass_module
import repleafgbm.sklearn as sklearn_module
from repleafgbm import RepLeafDataset, RepLeafRegressor, make_metric
from repleafgbm.backends import make_split_backend
from repleafgbm.core.booster import BoosterParams
from repleafgbm.core.leaf_models import ConstantLeafModel
from repleafgbm.core.multiclass import MulticlassBooster
from repleafgbm.core.survival import CoxPH, concordance_index, cox_deviance

ROUNDS, PATIENCE = 2000, 50


def frame(X, cat):
    return pd.DataFrame({f"f{j}": pd.Series(X[:, j]).map(lambda v: None if np.isnan(v) else f"c{int(v)}") if cat[j] else X[:, j] for j in range(X.shape[1])})


@contextlib.contextmanager
def plugged(log_leaf, min_events):
    """Let the library use exact leaf values, and count expected events (sums of the Hessian) instead of rows per leaf."""
    make_leaf, make_backend = sklearn_module.make_leaf_model, booster_module.make_split_backend

    def leaf(name, l2, **kw):
        return LogLeaf(l2=l2) if name == "constant" else make_leaf(name, l2=l2, **kw)

    def backend(name="auto"):
        b = make_split_backend(name)
        build = b.build_histograms

        def counted(*a, **k):
            h = build(*a, **k)
            h[:, :, 2] = h[:, :, 1]
            return h

        b.build_histograms = counted
        return b

    try:
        if log_leaf:
            sklearn_module.make_leaf_model = leaf
        if min_events:
            booster_module.make_split_backend = backend
        yield
    finally:
        sklearn_module.make_leaf_model, booster_module.make_split_backend = make_leaf, make_backend


TREE = dict(learning_rate=0.05, num_leaves=8, min_samples_leaf=10, leaf_model="constant", subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_data_per_group=20)


def fit_repleaf(p, X, cat, y, ntr, nva, seed):
    """One score per row. ``loss``: cox, coxmm, aft; every other key is a parameter of the library or of the loss."""
    p = {**TREE, **p}
    loss, log_leaf, m = p.pop("loss"), p.pop("log_leaf", False), p.pop("min_events", 0)
    start = p.pop("start", None)
    kw = {k: p.pop(k) for k in ("power", "diagonal", "noise", "sigma", "theta") if k in p}
    objective = inner = dict(cox=CoxPH, coxmm=CoxMM, aft=AFT, frailty=Frailty)[loss](**kw)
    if loss == "aft":
        metric = make_metric(lambda a, b: objective.loss(a, b, objective.scale(a, b)) / len(a), "aft_nll")
    elif loss == "frailty":
        metric = make_metric(objective.loss, "frailty_nll")
    else:
        metric = make_metric(cox_deviance, "cox_deviance")
    offset = np.zeros(len(y))
    if start == "ridge":
        assert ntr != nva and loss != "aft"
        offset = fit_ridge({}, X, cat, y, ntr, nva, seed)[0]
        known = {ntr: offset[:ntr], nva: offset[ntr:ntr + nva]}
        objective, score = Offset(inner, known), metric
        metric = make_metric(lambda a, b: score(a, b + known[len(a)]), "offset_loss")
    if m:
        p["min_samples_leaf"], p["min_data_per_group"] = m, max(m, 5)
    F = frame(X, cat)
    est = RepLeafRegressor(objective=objective, eval_metric=metric, n_estimators=ROUNDS, early_stopping_rounds=PATIENCE, random_state=seed, **p)
    with plugged(log_leaf, m):
        est.fit(F.iloc[:ntr], y[:ntr], eval_set=[(F.iloc[ntr:ntr + nva], y[ntr:ntr + nva])])
    raw = est._predict_raw(F) + offset
    info = dict(rounds=est.best_iteration_, objective=inner)
    if loss == "frailty":
        info["theta"] = inner.theta
    return (-raw if loss == "aft" else raw), info


def fit_two_heads(p, X, cat, y, ntr, nva, seed):
    p = {**TREE, **p}
    model = Cure() if p.pop("loss", None) == "cure" else TwoHeads(p.pop("s", 0.5))
    leaf = (LogLeaf if p.pop("log_leaf", False) else ConstantLeafModel)(l2=p.pop("l2_leaf", 1.0))
    p.pop("leaf_model")
    F = frame(X, cat)
    train = RepLeafDataset(F.iloc[:ntr], y[:ntr])
    valid = RepLeafDataset(F.iloc[ntr:ntr + nva], y[ntr:ntr + nva], metadata=train.metadata)
    b = MulticlassBooster(BoosterParams(n_estimators=ROUNDS, early_stopping_rounds=PATIENCE, random_state=seed, **p), model)
    b.fit(train, None, leaf, eval_sets=[("valid_0", valid)], eval_metric=make_metric(lambda a, r: model.loss(a, r) / (a > 0).sum(), "cox2"))
    return b.predict_raw(RepLeafDataset(F, metadata=train.metadata).get_raw_features(), None), dict(rounds=b.best_iteration_, model=model)


def fit_xgboost(p, X, cat, y, ntr, nva, seed):
    import xgboost as xgb

    F = frame(X, cat)
    for c in F.columns[np.asarray(cat, bool)]:
        F[c] = F[c].astype("category")
    p = dict(p)
    loss = p.pop("objective")
    q = dict(eta=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, seed=seed, nthread=1, tree_method="hist", objective=loss, max_cat_to_onehot=8, **p)
    rows = [slice(0, ntr), slice(ntr, ntr + nva), slice(0, len(y))]
    if loss == "survival:cox":
        d = [xgb.DMatrix(F.iloc[r], label=y[r], enable_categorical=True) for r in rows]
        q["eval_metric"] = "cox-nloglik"
    else:
        d = []
        for r in rows:
            t = np.abs(y[r])
            m = xgb.DMatrix(F.iloc[r], enable_categorical=True)
            m.set_float_info("label_lower_bound", t)
            m.set_float_info("label_upper_bound", np.where(y[r] > 0, t, np.inf))
            d.append(m)
        q["eval_metric"] = "aft-nloglik"
    b = xgb.train(q, d[0], ROUNDS, evals=[(d[1], "v")], early_stopping_rounds=PATIENCE, verbose_eval=False)
    raw = b.predict(d[2], output_margin=True, iteration_range=(0, b.best_iteration + 1)).astype(float)
    return (raw if loss == "survival:cox" else -raw), dict(rounds=b.best_iteration + 1)


def fit_catboost(p, X, cat, y, ntr, nva, seed):
    from catboost import CatBoostRegressor, Pool

    F = frame(X, cat).fillna({f"f{j}": "missing" for j in np.flatnonzero(cat)})
    names = [f"f{j}" for j in np.flatnonzero(cat)]
    m = CatBoostRegressor(**{**dict(loss_function="Cox", eval_metric="Cox", iterations=ROUNDS, learning_rate=0.05, depth=4, random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False), **p})
    m.fit(Pool(F.iloc[:ntr], y[:ntr], cat_features=names), eval_set=Pool(F.iloc[ntr:ntr + nva], y[ntr:ntr + nva], cat_features=names), early_stopping_rounds=PATIENCE)
    return m.predict(F, prediction_type="RawFormulaVal"), dict(rounds=m.tree_count_)


def ridge_cox(Z, y, lam, start=None):
    """Penalised linear Cox by Newton steps on the bound ``Z' E Z``, which can never raise the loss."""
    b = np.zeros(Z.shape[1]) if start is None else start.copy()
    loss = CoxMM()
    for _ in range(200):
        g, h = loss.grad_hess(y, Z @ b)
        c = h @ Z / h.sum()
        step = np.linalg.solve((Z * h[:, None]).T @ Z - h.sum() * np.outer(c, c) + lam * np.eye(len(b)), Z.T @ g + lam * b)
        b -= step
        if np.abs(step).max() < 1e-6:
            break
    return b


def linear_design(X, cat, ntr):
    """Standardised columns with medians for missing values, their flags, and one column per level."""
    cols = []
    for j in range(X.shape[1]):
        x = X[:, j]
        if cat[j]:
            for v in np.unique(x[:ntr][~np.isnan(x[:ntr])])[:50]:
                cols.append((x == v).astype(float))
            continue
        known = x[:ntr][~np.isnan(x[:ntr])]
        cols.append(np.where(np.isnan(x), np.median(known) if len(known) else 0.0, x))
        if np.isnan(x[:ntr]).any():
            cols.append(np.isnan(x).astype(float))
    Z = np.column_stack(cols)
    mean, sd = Z[:ntr].mean(0), Z[:ntr].std(0)
    keep = sd > 1e-9
    return np.clip((Z[:, keep] - mean[keep]) / sd[keep], -5, 5)


def fit_ridge(p, X, cat, y, ntr, nva, seed):
    Z, best, b = linear_design(X, cat, ntr), None, None
    for lam in np.geomspace(3000, 0.3, 14):
        b = ridge_cox(Z[:ntr], y[:ntr], lam, b)
        v = cox_deviance(y[ntr:ntr + nva], Z[ntr:ntr + nva] @ b)
        if best is None or v < best[0]:
            best = (v, lam, b)
    return Z @ best[2], dict(rounds=best[1])


MODELS = dict(repleaf=fit_repleaf, two_heads=fit_two_heads, xgboost=fit_xgboost, catboost=fit_catboost, ridge=fit_ridge)


def run(family, p, X, cat, y, ntr, nva, seed):
    """All scores of one model on one split."""
    raw, info = MODELS[family](p, X, cat, y, ntr, nva, seed)
    tr, va, te = slice(0, ntr), slice(ntr, ntr + nva), slice(ntr + nva, None)
    times = S.horizons(y[tr])
    if family == "two_heads":
        m = info["model"]
        own = [m.curves(y[tr], raw[tr], raw[r], times) if isinstance(m, Cure) else two_head_curves(y[tr], raw[tr], raw[r], m, times) for r in (tr, te)]
        risk, curves = expected_rank(own[1], times, own[0].mean(0)), dict(own=own[1])
    else:
        risk = raw[te]
        curves = {} if "theta" not in info else dict(frailty=info["objective"].curves(y[tr], raw[tr], raw[te], times))
        curves |= {k: S.ph_curves(k, y[tr], raw[tr], y[va], raw[va], raw[te], times) for k in ("train", "slope", "marginal")}
    out = S.evaluate(y[tr], y[va], y[te], risk, curves, times)
    if family != "two_heads":
        out["deviance"] = cox_deviance(y[te], S.slope(y[va], raw[va]) * raw[te])
        out["slope"] = S.slope(y[va], raw[va])
    return {**out, "rounds": info["rounds"], **({"theta": info["theta"]} if "theta" in info else {})}


__all__ = ["MODELS", "concordance_index", "multiclass_module", "run"]
