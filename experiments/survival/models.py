"""Every model of the comparison behind one call: ``run(family, p, X, cat, y, ntr, nva, seed) -> scores on the test rows``.

A ``fit_*`` returns one score per row (or several) and a dict: ``rounds``; ``valid``, its own loss on the validation rows;
``curves(rows, times)`` unless the scores are log relative risks under proportional hazards."""
from __future__ import annotations

import contextlib
import copy

import numpy as np
import pandas as pd
import scoring as S
from scipy.special import ndtri
from candidates import AFT, CoxMM, Cure, Frailty, LogLeaf, Offset, PlainLeaf, SlicedCox, TwoHeads, expected_rank, two_head_curves
from theories import FirstHitting, OneHead, OwnLaw, Pull, SlopeLeaf, TimedChance, seen_by, widths

import repleafgbm.core.booster as booster_module
import repleafgbm.core.linear_cox as linear_cox
import repleafgbm.core.multiclass as multiclass_module
import repleafgbm.sklearn as sklearn_module
from repleafgbm import RepLeafDataset, RepLeafRegressor, RepLeafSurvival, make_metric
from repleafgbm.backends import make_split_backend
from repleafgbm.core.booster import BoosterParams
from repleafgbm.core.leaf_models import ConstantLeafModel
from repleafgbm.core.multiclass import MulticlassBooster
from repleafgbm.core.survival import CoxPH, concordance_index, cox_deviance, log_baseline_hazard

ROUNDS, PATIENCE = 2000, 50


def frame(X, cat):
    return pd.DataFrame({f"f{j}": pd.Series(X[:, j]).map(lambda v: None if np.isnan(v) else f"c{int(v)}") if cat[j] else X[:, j] for j in range(X.shape[1])})


@contextlib.contextmanager
def plugged(log_leaf, min_events, slope=None):
    """Let the library use exact leaf values, and count expected events (sums of the Hessian) instead of rows per leaf."""
    make_leaf, make_backend = sklearn_module.make_leaf_model, booster_module.make_split_backend

    def leaf(name, l2, **kw):
        if slope is not None:
            return SlopeLeaf(l2, slope)
        if name != "constant":
            return make_leaf(name, l2=l2, **kw)
        return LogLeaf(l2=l2) if log_leaf else PlainLeaf(l2=l2)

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
        sklearn_module.make_leaf_model = leaf
        if min_events:
            booster_module.make_split_backend = backend
        yield
    finally:
        sklearn_module.make_leaf_model, booster_module.make_split_backend = make_leaf, make_backend


class Censored(RepLeafRegressor):
    """The estimator with any loss for signed times; the library itself lets only its own Cox loss through."""

    _censored = True

    def _build_objective(self):
        return copy.deepcopy(self.objective)


TREE = dict(learning_rate=0.05, num_leaves=8, min_samples_leaf=10, leaf_model="constant", subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_data_per_group=20)


def path_of(fitted):
    """The loss on the validation rows after every round."""
    return list(next(iter(next(iter(fitted.evals_result_.values())).values())))


def fit_repleaf(p, X, cat, y, ntr, nva, seed):
    """One score per row. ``loss``: cox, coxmm, aft; every other key is a parameter of the library or of the loss."""
    p = {**TREE, **p}
    loss, log_leaf, m = p.pop("loss"), p.pop("log_leaf", False), p.pop("min_events", 0)
    start, shift, pull, slope = p.pop("start", None), p.pop("shift", 0), p.pop("pull", 0), p.pop("slope", None)
    rounds = p.pop("rounds", None)  # known already: learn from ntr rows without looking at others
    kw = {k: p.pop(k) for k in ("power", "noise", "sigma", "theta") if k in p}
    objective = inner = dict(cox=CoxPH, coxmm=CoxMM, aft=AFT, frailty=Frailty)[loss](**kw)
    if loss == "aft":
        metric = make_metric(lambda a, b: objective.loss(a, b, objective.scale(a, b)) / len(a), "aft_nll")  # sigma of the training rows is too small
    elif loss == "frailty":
        metric = make_metric(objective.loss, "frailty_nll")
    else:
        metric = make_metric(cox_deviance, "cox_deviance")
    offset = np.zeros(len(y))
    see_start, design = p.pop("see_start", False), p.pop("design", "plain")
    if start or pull:
        assert ntr != nva and loss != "aft" and start in (None, "crossfit")
        formula = crossfit_ridge(X, cat, y, ntr, seed, design=design)[0]
        known = {ntr: formula[:ntr], nva: formula[ntr:ntr + nva]}
    if pull:
        assert loss == "coxmm"
        objective = inner = Pull(pull, known)
    if start:
        offset = formula
        objective, score = Offset(inner, known), metric
        metric = make_metric(lambda a, b: score(a, b + known[len(a)]), "offset_loss")
    if m:
        p["min_samples_leaf"], p["min_data_per_group"] = m, max(m, 5)
    if all(cat) and not see_start:
        p["leaf_model"] = "constant"  # as the library advises: linear leaves need a numerical column
    F = frame(X, cat).assign(**({"start": offset} if see_start else {}))
    if rounds is not None:
        assert loss == "coxmm" and not pull
        if rounds:
            est = Censored(objective=objective, eval_metric=metric, n_estimators=rounds, random_state=seed + shift, **p)
            with plugged(log_leaf, m, slope):
                est.fit(F.iloc[:ntr], y[:ntr])
            offset = est._predict_raw(F) + offset
        return offset, dict(rounds=rounds, valid=np.nan)
    est = Censored(objective=objective, eval_metric=metric, n_estimators=ROUNDS, early_stopping_rounds=PATIENCE, random_state=seed + shift, **p)
    with plugged(log_leaf, m, slope):
        est.fit(F.iloc[:ntr], y[:ntr], eval_set=[(F.iloc[ntr:ntr + nva], y[ntr:ntr + nva])])
    raw = est._predict_raw(F) + offset
    info = dict(rounds=est.best_iteration_, objective=inner, valid=est.best_score_, path=path_of(est))
    if start and loss == "coxmm":
        info["path"] = [cox_deviance(y[ntr:ntr + nva], offset[ntr:ntr + nva]), *info["path"]]  # with no tree at all
    if loss == "frailty":
        info["theta"] = inner.theta = inner.history[est.best_iteration_ - 1]
        info["curves"] = lambda rows, at: inner.curves(y[:ntr], raw[:ntr], raw[rows], at)
    if loss == "aft":
        sigma = info["sigma"] = inner.scale(y[ntr:ntr + nva], raw[ntr:ntr + nva])  # that of the training rows is too small
        info["curves"] = lambda rows, at: inner.curves(raw[rows], sigma, at)
        return -raw, info
    return raw, info


def fit_two_heads(p, X, cat, y, ntr, nva, seed):
    p = {**TREE, **p}
    kind, start, rounds = p.pop("loss", None), p.pop("start", None), p.pop("rounds", None)
    model = dict(cure=Cure, hitting=FirstHitting).get(kind, lambda: OwnLaw(p.pop("s", 0.5), clock=p.pop("clock")) if kind == "law" else TwoHeads(p.pop("s", 0.5)))()
    one = p.pop("one_head", False)
    leaf = (LogLeaf if p.pop("log_leaf", False) else ConstantLeafModel)(l2=p.get("l2_leaf", 1.0))
    if one:
        exact = dict(hitting=(), cure=(1,)).get(kind, (0,))
        leaf = OneHead(p.get("l2_leaf", 1.0), exact, (1.0, 1.0) if kind in ("hitting", "cure") else (1.0, model.s**2))
    elif isinstance(model, Cure):
        leaf.columns = (1,)
    p.pop("leaf_model")
    F = frame(X, cat)
    train = RepLeafDataset(F.iloc[:ntr], y[:ntr])
    valid = RepLeafDataset(F.iloc[ntr:ntr + nva], y[ntr:ntr + nva], metadata=train.metadata)
    offset = np.zeros((len(y), 2))
    if start:
        offset[:, 0] = crossfit_ridge(X, cat, y, ntr, seed)[0]
    boosted = OffsetHeads(model, {ntr: offset[:ntr], nva: offset[ntr:ntr + nva]}) if start else model
    b = MulticlassBooster(BoosterParams(n_estimators=rounds or ROUNDS, early_stopping_rounds=PATIENCE if rounds is None else None, random_state=seed, **p), boosted)
    times = S.horizons(y[:ntr])
    if rounds is not None:
        assert kind is None and start
        raw = offset
        if rounds:
            b.fit(train, None, leaf)
            raw = b.predict_raw(RepLeafDataset(F, metadata=train.metadata).get_raw_features(), None) + offset
        return raw, dict(rounds=rounds, valid=np.nan, model=model)
    score = (lambda a, r: S.grouped_nll(a, model.curves(r, times), times)) if kind == "hitting" else (lambda a, r: boosted.loss(a, r) / (a > 0).sum())
    b.fit(train, None, leaf, eval_sets=[("valid_0", valid)], eval_metric=make_metric(score, "cox2"))
    if kind == "hitting":
        model.clock = model.history[b.best_iteration_ - 1]
    raw = b.predict_raw(RepLeafDataset(F, metadata=train.metadata).get_raw_features(), None) + offset

    def curves(rows, at):
        if isinstance(model, Cure):
            return model.curves(y[:ntr], raw[:ntr], raw[rows], at)
        if kind == "hitting":
            return model.curves(raw[rows], at)
        return two_head_curves(y[:ntr], raw[:ntr], raw[rows], model, at)

    info = dict(rounds=b.best_iteration_, valid=b.best_score_, curves=curves, path=path_of(b))
    if start:
        info["path"] = [boosted.loss(y[ntr:ntr + nva], np.zeros((nva, 2))) / (y[ntr:ntr + nva] > 0).sum(), *info["path"]]
    if one:
        info["second"] = float(np.mean(leaf.kept[:b.best_iteration_]))  # share of rounds that went to the second score
    return raw, info


def fit_xgboost(p, X, cat, y, ntr, nva, seed):
    import xgboost as xgb

    F = frame(X, cat)
    for c in F.columns[np.asarray(cat, bool)]:
        F[c] = pd.Categorical(F[c], categories=sorted(F[c].iloc[:ntr].dropna().unique()))
    p = dict(p)
    loss, start = p.pop("objective"), p.pop("start", False)
    q = dict(eta=0.05, max_depth=p.pop("max_depth", 3), subsample=0.8, colsample_bytree=0.8, seed=seed, nthread=1, tree_method="hist", objective=loss, max_cat_to_onehot=8, **p)
    rows = [slice(0, ntr), slice(ntr, ntr + nva), slice(0, len(y))]
    if loss == "survival:cox":
        d = [xgb.DMatrix(F.iloc[r], label=y[r], enable_categorical=True) for r in rows]
        q["eval_metric"] = "cox-nloglik"
        if start:  # the linear start that our own model has
            offset = crossfit_ridge(X, cat, y, ntr, seed)[0]
            for m, r in zip(d, rows):
                m.set_base_margin(offset[r])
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
    info = dict(rounds=b.best_iteration + 1, valid=b.best_score)
    if loss == "survival:cox":
        return raw, info
    law = AFT(q.get("aft_loss_distribution", "normal"))
    sigma = law.scale(y[ntr:ntr + nva], raw[ntr:ntr + nva])  # as for our own model: that of the training rows is too small
    return -raw, dict(info, curves=lambda rows, at: law.curves(raw[rows], sigma, at))


def fit_catboost(p, X, cat, y, ntr, nva, seed):
    from catboost import CatBoostRegressor, Pool

    F = frame(X, cat).fillna({f"f{j}": "missing" for j in np.flatnonzero(cat)})
    names = [f"f{j}" for j in np.flatnonzero(cat)]
    p, rows = dict(p), [slice(0, ntr), slice(ntr, ntr + nva)]
    offset = crossfit_ridge(X, cat, y, ntr, seed)[0] if p.pop("start", False) else np.zeros(len(y))
    train, valid = (Pool(F.iloc[r], y[r], cat_features=names, baseline=offset[r]) for r in rows)
    m = CatBoostRegressor(**{**dict(loss_function="Cox", eval_metric="Cox", iterations=ROUNDS, learning_rate=0.05, depth=4, random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False), **p})
    m.fit(train, eval_set=valid, early_stopping_rounds=PATIENCE)
    return m.predict(F, prediction_type="RawFormulaVal") + offset, dict(rounds=m.tree_count_, valid=next(iter(m.get_best_score()["validation"].values())))


def ridge_cox(Z, y, lam, start=None):
    return linear_cox.ridge_cox(Z, y, np.ones(len(y)), lam, start)


def linear_design(X, cat, ntr, design="plain"):
    """Standardised columns: medians for missing values and their flags; the 50 most frequent levels, the rest, and missing.
    "rank" adds the normal scores of every number, "bends" lets its line bend at the quartiles."""
    return _design(X, cat, ntr, design)[0]


def _design(X, cat, ntr, design):
    cols, levels = [], []
    for j in range(X.shape[1]):
        x = X[:, j]
        if cat[j]:
            level, count = np.unique(x[:ntr][~np.isnan(x[:ntr])], return_counts=True)
            level = level[np.argsort(-count, kind="stable")[:50]]
            cols += [(x == v).astype(float) for v in level]
            cols += [(~np.isnan(x) & ~np.isin(x, level)).astype(float), np.isnan(x).astype(float)]
            levels += [True] * (len(cols) - len(levels))
            continue
        known = x[:ntr][~np.isnan(x[:ntr])]
        full = np.where(np.isnan(x), np.median(known) if len(known) else 0.0, x)
        cols.append(full)
        values = len(np.unique(known))
        if design == "rank" and values > 2:
            order = np.sort(known)
            place = (np.searchsorted(order, full, "left") + np.searchsorted(order, full, "right")) / 2
            cols.append(ndtri((place + 0.5) / (len(known) + 1)))
        if design == "bends" and values > 8:
            cols += [np.maximum(full - q, 0.0) for q in np.unique(np.quantile(known, [0.25, 0.5, 0.75]))]
        if np.isnan(x[:ntr]).any():
            cols.append(np.isnan(x).astype(float))
        levels += [False] * (len(cols) - len(levels))
    Z = np.column_stack(cols)
    mean, sd = Z[:ntr].mean(0), Z[:ntr].std(0)
    keep = sd > 1e-9
    return np.clip((Z[:, keep] - mean[keep]) / sd[keep], -5, 5), np.array(levels)[keep]


LAMBDAS = np.geomspace(3000, 0.3, 14)


def crossfit_ridge(X, cat, y, ntr, seed, folds=5, design="plain"):
    """Ridge Cox scores that no training row helped to fit, the full fit for all other rows, and the chosen penalty.
    "groups": levels are penalised ten times less, as much, or ten times more than numbers, whichever predicts held-out rows best."""
    Z, levels = _design(X, cat, ntr, design)
    if design == "groups" and levels.any() and not levels.all():
        fits = [_crossfit(Z * np.where(levels, 10.0**e, 1.0), y, ntr, seed, folds) for e in (0, 0.5, -0.5)]
        return min(fits, key=lambda f: cox_deviance(y[:ntr], f[0][:ntr]))
    return _crossfit(Z, y, ntr, seed, folds)


def _crossfit(Z, y, ntr, seed, folds):
    fold = np.empty(ntr, int)
    r = np.random.default_rng(seed)
    for rows in (np.flatnonzero(y[:ntr] > 0), np.flatnonzero(y[:ntr] < 0)):
        fold[r.permutation(rows)] = np.arange(len(rows)) % folds
    out = np.empty((len(LAMBDAS), ntr))
    for k in range(folds):
        fit, held, b = np.flatnonzero(fold != k), np.flatnonzero(fold == k), None
        for i, lam in enumerate(LAMBDAS):
            b = ridge_cox(Z[fit], y[fit], lam * len(fit) / ntr, b)
            out[i, held] = Z[held] @ b - (Z[fit] @ b).mean()
    best = int(np.argmin([cox_deviance(y[:ntr], o) for o in out]))
    b = None
    for lam in LAMBDAS[:best + 1]:
        b = ridge_cox(Z[:ntr], y[:ntr], lam, b)
    score = Z @ b - (Z[:ntr] @ b).mean()
    score[:ntr] = out[best]
    return score, LAMBDAS[best]


class OffsetHeads:
    """A loss with several scores per row, started from known ones."""

    integer_labels = False

    def __init__(self, inner, known):
        self.inner, self.known, self.name, self.n_classes = inner, known, inner.name, inner.n_classes

    def init_score(self, y, weight=None):
        return self.inner.init_score(y, weight)

    def grad_hess(self, y, raw):
        return self.inner.grad_hess(y, raw + self.known[len(y)])

    def loss(self, y, raw):
        return self.inner.loss(y, raw + self.known[len(y)])

    def transform(self, raw):
        return raw


def cut_rows(y, edges):
    """Every row once per slice of time that it reached: person, slice, and the signed time of its end within the slice.
    Slice k covers (edges[k-1], edges[k]]; who lives on is censored at the cut."""
    t = np.abs(y)
    last = np.searchsorted(edges, t, side="left")
    person = np.repeat(np.arange(len(y)), last + 1)
    k = np.concatenate([np.arange(m + 1) for m in last])
    return person, k, np.where(k == last[person], y[person], -np.r_[edges, np.inf][k])


def fit_hazard(p, X, cat, y, ntr, nva, seed):
    """Hazard h0(t) exp(F0(x) + F(x, t)): F0 is the cross-fitted linear Cox model (or 0) and trees may split on the time slice.

    With one slice this is ``log`` (or ``start``) itself, and curves always fall."""
    p = {**TREE, **p}
    slices, start = p.pop("slices", 8), p.pop("start", None)
    leaf = LogLeaf if p.pop("log_leaf", True) else ConstantLeafModel
    p.pop("leaf_model")
    f0 = crossfit_ridge(X, cat, y, ntr, seed)[0] if start == "ridge" else np.zeros(len(y))
    ytr = y[:ntr]
    edges = np.unique(np.quantile(ytr[ytr > 0], np.linspace(0, 1, slices + 1)[1:-1], method="lower"))
    edges = edges[edges < ytr.max()]  # an empty last slice would have no baseline
    F, sets, known, table = frame(X, cat), [], {}, {}
    for rows in (np.arange(ntr), np.arange(ntr, ntr + nva)):
        person, k, end = cut_rows(y[rows], edges)
        assert len(end) not in known
        known[len(end)] = table[len(sets)] = (k, f0[rows][person])
        sets.append((F.iloc[rows[person]].assign(slice=k.astype(float)).reset_index(drop=True), end))
    loss = SlicedCox(known)
    for limit in ("min_samples_leaf", "min_data_per_group"):  # given in people, counted in slices
        p[limit] = round(p[limit] * len(sets[0][0]) / ntr)
    train = RepLeafDataset(*sets[0])
    valid = RepLeafDataset(*sets[1], metadata=train.metadata)
    b = booster_module.Booster(BoosterParams(n_estimators=ROUNDS, early_stopping_rounds=PATIENCE, random_state=seed, **p), loss)
    b.fit(train, None, leaf(l2=p.get("l2_leaf", 1.0)), eval_sets=[("valid_0", valid)], eval_metric=make_metric(loss.loss, "hazard"))
    raw = np.column_stack([b.predict_raw(RepLeafDataset(F.assign(slice=float(k)), metadata=train.metadata).get_raw_features(), None) for k in range(len(edges) + 1)])
    k, start_of = table[0]
    base = [log_baseline_hazard(sets[0][1][k == j], (start_of + raw[cut_rows(ytr, edges)[0], k])[k == j]) for j in range(len(edges) + 1)]

    def curves(rows, at):
        total = np.zeros((len(rows), len(at)))
        for j, (t, h) in enumerate(base):  # events of slice j only; after the slice its share stays
            total += np.exp(np.minimum((f0[rows] + raw[rows, j])[:, None] + np.r_[-np.inf, h][np.searchsorted(t, at, side="right")][None, :], 6.5))
        return np.exp(-total)

    return raw, dict(rounds=b.best_iteration_, valid=b.best_score_, curves=curves)


def fit_timed(p, X, cat, y, ntr, nva, seed):
    """Learn "had the event by time z" directly, at several z at once, under the weights of the Brier score. Boosting starts from
    the curves of the cross-fitted linear Cox model (``start``) or of the whole table; trees may split on z."""
    p = {**TREE, **p}
    k, start = p.pop("times", 8), p.pop("start", True)
    p.pop("leaf_model")
    ytr = y[:ntr]
    at = np.unique(np.quantile(ytr[ytr > 0], (np.arange(k) + 0.5) / k * 0.9 + 0.02))
    seen = S.kaplan_meier(ytr, at, censoring=True) >= 0.2  # as in scoring.horizons: later rows would weigh too much
    at = at[seen] if seen.sum() >= 3 else at[:3]
    f0 = crossfit_ridge(X, cat, y, ntr, seed)[0] if start else np.zeros(len(y))
    f0 = f0 * (S.slope(ytr, f0[:ntr]) if start else 1.0)
    chance = lambda rows, times: S.breslow_curves(ytr, f0[:ntr], f0[rows], times)  # noqa: E731
    logit = lambda s: np.clip(np.log(np.maximum(1 - s, 1e-9)) - np.log(np.maximum(s, 1e-9)), -12, 12)  # noqa: E731
    loss, F, sets = TimedChance(), frame(X, cat), []
    for rows in (np.arange(ntr), np.arange(ntr, ntr + nva)):
        i, j, state, w = seen_by(y[rows], ytr, at)
        w = w * widths(at)[j]
        assert len(i) not in loss.known
        loss.known[len(i)] = (w, logit(chance(rows, at))[i, j])
        sets.append((F.iloc[rows[i]].assign(slice=j.astype(float)).reset_index(drop=True), state))
    for limit in ("min_samples_leaf", "min_data_per_group"):  # given in people, counted in repeats
        p[limit] = round(p[limit] * len(sets[0][0]) / ntr)
    train = RepLeafDataset(*sets[0])
    b = booster_module.Booster(BoosterParams(n_estimators=ROUNDS, early_stopping_rounds=PATIENCE, random_state=seed, **p), loss)
    b.fit(train, None, ConstantLeafModel(l2=p.get("l2_leaf", 1.0)), eval_sets=[("valid_0", RepLeafDataset(*sets[1], metadata=train.metadata))],
          eval_metric=make_metric(loss.loss, "timed"))
    raw = np.column_stack([b.predict_raw(RepLeafDataset(F.assign(slice=float(j)), metadata=train.metadata).get_raw_features(), None) for j in range(len(at))])

    def curves(rows, times):  # the correction on the logit scale, linear between the learned times in units of the common hazard
        clock = lambda t: np.log(-np.log(np.clip(S.kaplan_meier(ytr, t), 1e-6, 1 - 1e-6)))  # noqa: E731
        knots, u = clock(at), clock(times)
        change = np.array([np.interp(u, knots, r) for r in raw[rows]])
        s = 0.5 * (1 - np.tanh(0.5 * (logit(chance(rows, times)) + change)))
        return np.minimum.accumulate(s, axis=1)

    return raw, dict(rounds=b.best_iteration_, valid=b.best_score_, curves=curves)


def fit_ridge(p, X, cat, y, ntr, nva, seed):
    if "design" in p:  # exactly the linear part of a model that starts from it: no validation row is used
        raw, lam = crossfit_ridge(X, cat, y, ntr, seed, design=p["design"])
        return raw, dict(rounds=lam, valid=cox_deviance(y[ntr:ntr + nva], raw[ntr:ntr + nva]))
    if p.get("all"):  # every known row learns; its own score comes from a fit without it
        raw, lam = crossfit_ridge(X, cat, y, ntr + nva, seed)
        return raw, dict(rounds=lam, valid=cox_deviance(y[ntr:ntr + nva], raw[ntr:ntr + nva]))
    Z, best, b = linear_design(X, cat, ntr), None, None
    for lam in LAMBDAS:
        b = ridge_cox(Z[:ntr], y[:ntr], lam, b)
        v = cox_deviance(y[ntr:ntr + nva], Z[ntr:ntr + nva] @ b)
        if best is None or v < best[0]:
            best = (v, lam, b)
    return Z @ best[2], dict(rounds=best[1], valid=best[0])


def fit_sksurv(p, X, cat, y, ntr, nva, seed):
    """scikit-survival's boosted Cox trees (rounds chosen on the validation rows, like everyone else) or survival forest.

    A boosted leaf holds a mean residual (O - E) / n where the others divide by the Hessian, about E: the learning rate is
    raised by rows / events to make the steps alike. The forest works on 200 distinct times to bound its memory."""
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest

    p = dict(p)
    kind = p.pop("kind")
    Z, ytr, rows = linear_design(X, cat, ntr), y[:ntr], slice(ntr, ntr + nva)
    t = np.abs(ytr)
    if kind == "forest":
        grid = np.unique(np.quantile(t, np.linspace(0, 1, 201), method="higher"))
        t = grid[np.searchsorted(grid, t)]
    target = np.array([(v > 0, u) for v, u in zip(ytr, t)], dtype=[("event", bool), ("time", float)])
    if kind == "forest":
        m = RandomSurvivalForest(**{**dict(n_estimators=200, min_samples_leaf=15, max_features="sqrt", n_jobs=1, random_state=seed), **p}).fit(Z[:ntr], target)
        curves = lambda r, at: step_curves(m, Z[r], at)  # noqa: E731
        at = S.horizons(ytr)
        return np.log(np.maximum(m.predict(Z), 1e-12)), dict(rounds=len(m.estimators_), curves=curves, valid=S.grouped_nll(y[rows], curves(rows, at), at), either=True)
    rate = min(1.0, 0.05 * ntr / (ytr > 0).sum())
    m = GradientBoostingSurvivalAnalysis(**{**dict(learning_rate=rate, max_depth=3, subsample=0.8, max_features=0.8, n_estimators=ROUNDS, random_state=seed), **p})
    best = [np.inf, 0]

    def stop(i, model, scope):  # early stopping with patience, as everywhere else
        if i == 0:
            stop.f = np.zeros(nva)
        stop.f += model.learning_rate * model.estimators_[i, 0].predict(Z[rows].astype(np.float32))
        loss = cox_deviance(y[rows], stop.f)
        if loss < best[0]:
            best[:] = [loss, i]
        return i - best[1] >= PATIENCE

    m.fit(Z[:ntr], target, monitor=stop)
    raw = sum(m.learning_rate * e[0].predict(Z.astype(np.float32)) for e in m.estimators_[:best[1] + 1])
    return raw, dict(rounds=best[1] + 1, valid=best[0])


def step_curves(m, Z, at):
    s = m.predict_survival_function(Z, return_array=True)
    return np.c_[np.ones(len(s)), s][:, np.searchsorted(m.unique_times_, at, side="right")]


def fit_pick(p, X, cat, y, ntr, nva, seed):
    """The best of several settings of one family by its own loss on the validation rows."""
    fits = [MODELS[p["family"]](q, X, cat, y, ntr, nva, seed) for q in p["among"]]
    choose = np.argmax if p.get("maximize") else np.argmin  # CatBoost reports the Cox log likelihood
    best = int(choose([info["valid"] for _, info in fits]))
    return fits[best][0], dict(fits[best][1], picked=best)


def fit_library(p, X, cat, y, ntr, nva, seed):
    """The estimator as its users call it, with its own defaults, its own linear start and its own curves."""
    F = frame(X, cat)
    m = RepLeafSurvival(**{**dict(n_estimators=ROUNDS, early_stopping_rounds=PATIENCE, random_state=seed), **p})
    if m.n_folds is not None:
        m.fit(F.iloc[:ntr + nva], y[:ntr + nva])
    else:
        m.fit(F.iloc[:ntr], y[:ntr], eval_set=[(F.iloc[ntr:ntr + nva], y[ntr:ntr + nva])])
    return m.predict(F), dict(rounds=m.best_iteration_, valid=m.best_score_, curves=lambda rows, at: m.predict_survival_function(F.iloc[rows], at))


def fit_blend(p, X, cat, y, ntr, nva, seed):
    """A mix of two models of log relative risk; the share is chosen on the validation rows."""
    (a, one), (b, two) = [MODELS[family](q, X, cat, y, ntr, nva, seed) for family, q in p["members"]]
    rows = slice(ntr, ntr + nva)
    share = min(np.linspace(0, 1, 11), key=lambda w: cox_deviance(y[rows], w * a[rows] + (1 - w) * b[rows]))
    raw = share * a + (1 - share) * b
    return raw, dict(rounds=two["rounds"], valid=cox_deviance(y[rows], raw[rows]), picked=share)


def quarters(y, seed, folds):
    """A part for every known row, with the same number of events in each."""
    r, fold = np.random.default_rng([seed, 4]), np.empty(len(y), int)
    for rows in (np.flatnonzero(y > 0), np.flatnonzero(y < 0)):
        fold[r.permutation(rows)] = np.arange(len(rows)) % folds
    return fold


def pooled_rounds(paths):
    """The round where the mean loss of all parts is lowest; 0 = no trees. A part that stopped early keeps its last loss."""
    long = max(map(len, paths))
    return int(np.argmin(np.mean([np.r_[v, np.full(long - len(v), v[-1])] for v in paths], axis=0)))


def fit_refit(p, X, cat, y, ntr, nva, seed):
    """One model on every known row. ``folds`` models tell the number of rounds: 1 = the split all models share, 4 = every known row
    is held out once. ``rule``: "pool" as in ``pooled_rounds``, or "mean" of the best rounds. ``copies`` with other random numbers are averaged.
    A held-out row keeps the score of the model that did not learn from it: the repair of the curves needs such rows. All curves share one
    baseline, as in ``fit_rotate``: that of a part lacks the events of its own held-out rows, so four of them would disagree in the wrong direction."""
    family, q = p["member"]
    folds, n = p.get("folds", 4), ntr + nva
    fold = quarters(y[:n], seed + p.get("split", 0), folds) if folds > 1 else np.r_[np.full(ntr, -1), np.zeros(nva, int)]
    place, parts = np.empty((folds, len(y)), int), []
    for k in range(folds):
        order = np.concatenate([np.flatnonzero(fold != k), np.flatnonzero(fold == k), np.arange(n, len(y))])
        place[k, order] = np.arange(len(y))
        parts.append(MODELS[family](dict(q), X[order], cat, y[order], int((fold != k).sum()), int((fold == k).sum()), seed))
    if p.get("rule", "pool") == "pool":
        rounds = pooled_rounds([info["path"] for _, info in parts])
    else:
        rounds = max(1, round(np.mean([info["rounds"] for _, info in parts])))
    shifts = [q.get("shift", 0) + 1000 * c for c in range(p.get("copies", 1))]
    finals = [MODELS[family](dict(q, rounds=rounds, **({"shift": v} if v else {})), X, cat, y, n, 0, seed) for v in shifts]
    raw = np.mean([score - score[:n].mean(0) for score, _ in finals], axis=0)
    held = fold if rounds else np.full(n, -1)  # without trees the known rows already have scores of linear models that did not see them
    for k, (score, _) in enumerate(parts):
        mine = np.flatnonzero(held == k)
        raw[mine] = score[place[k, mine]] - score[place[k, :n]].mean(0)
    info = dict(rounds=rounds, valid=cox_deviance(y[ntr:n], raw[ntr:n] if raw.ndim == 1 else raw[ntr:n, 0]))
    if "model" in finals[0][1]:
        assert len(finals) == 1, "curves are not averaged"
        info["curves"] = lambda rows, at: two_head_curves(y[:n], raw[:n], raw[rows], finals[0][1]["model"], at)
    return raw, info


def fit_rotate(p, X, cat, y, ntr, nva, seed):
    """One model per part of the known rows held out, so that every event helps to learn and to choose the number of rounds.
    A known row gets the score of the model that did not learn from it, all other rows the mean of the models. ``split``: other parts, for a placebo.
    With a second score both are averaged; the curves take one clock and one baseline from all known rows, as in ``fit_refit``."""
    family, q = p["member"]
    folds, n = p.get("folds", 4), ntr + nva
    fold = quarters(y[:n], seed + p.get("split", 0), folds)
    raw, rounds, picks = None, [], {}
    for k in range(folds):
        order = np.concatenate([np.flatnonzero(fold != k), np.flatnonzero(fold == k), np.arange(n, len(y))])
        score, info = MODELS[family](dict(q), X[order], cat, y[order], int((fold != k).sum()), int((fold == k).sum()), seed)
        assert "curves" not in info or family == "two_heads" and "loss" not in q, "only log hazards can be averaged"
        one = np.empty_like(score)
        one[order] = score - score[:n].mean(0)
        raw = np.zeros_like(score) if raw is None else raw
        raw[:n][fold == k] = one[:n][fold == k]
        raw[n:] += one[n:] / folds
        rounds.append(info["rounds"])
        if "picked" in info:
            picks[f"picked_{k}"] = info["picked"]
    out = dict(**picks, rounds=float(np.mean(rounds)), valid=cox_deviance(y[ntr:n], raw[ntr:n] if raw.ndim == 1 else raw[ntr:n, 0]))
    if raw.ndim > 1:
        clock = TwoHeads(q.get("s", 0.5))
        clock.init_score(y[:n])
        out["curves"] = lambda rows, at: two_head_curves(y[:n], raw[:n], raw[rows], clock, at)
    return raw, out


def fit_aft_folds(p, X, cat, y, ntr, nva, seed):
    """Fold models for AFT, whose members have curves of their own: log times and curves are averaged.
    A known row gets those of the model that did not learn from it, so the common repair meets honest curves."""
    n = ntr + nva
    fold = quarters(y[:n], seed, 4)
    scores, curves_of, info = [], [], {}
    for k in range(4):
        order = np.concatenate([np.flatnonzero(fold != k), np.flatnonzero(fold == k), np.arange(n, len(y))])
        place = np.argsort(order)
        score, one = fit_pick(p, X[order], cat, y[order], int((fold != k).sum()), int((fold == k).sum()), seed)
        scores.append(score[place])
        curves_of.append(lambda rows, at, f=one["curves"], place=place: f(place[rows], at))
        info[f"picked_{k}"], info[f"rounds_{k}"], info[f"valid_{k}"] = one["picked"], one["rounds"], one["valid"]

    def join(each, rows):
        out = np.mean(each, axis=0)
        known = np.flatnonzero(rows < n)
        out[known] = np.stack(each)[fold[rows[known]], known]
        return out

    def curves(rows, at):
        rows = np.arange(len(y))[rows]
        return join([f(rows, at) for f in curves_of], rows)

    mean = {v: float(np.mean([info[f"{v}_{k}"] for k in range(4)])) for v in ("rounds", "valid")}
    return join(scores, np.arange(len(y))), dict(info, **mean, curves=curves)


def fit_mixture(p, X, cat, y, ntr, nva, seed):
    """The curves of several theories, mixed. The shares maximise the likelihood of the validation rows (EM), with ``prior``
    imaginary rows that no theory explains better than another."""
    fits = [MODELS[family](q, X, cat, y, ntr, nva, seed) for family, q in p["members"]]
    parts = [info.get("curves", lambda rows, at, raw=raw: S.breslow_curves(y[:ntr], raw[:ntr], raw[rows], at)) for raw, info in fits]
    rows, times = np.arange(ntr, ntr + nva), S.horizons(y[:ntr])
    chance = np.column_stack([S.grouped_chance(y[rows], c(rows, times), times) for c in parts])
    k, prior = len(parts), p.get("prior", 30.0)
    share = np.full(k, 1 / k)
    for _ in range(300):
        own = share * chance
        share = ((own / own.sum(1, keepdims=True)).sum(0) + prior / k) / (nva + prior)
    curves = lambda r, at: sum(w * c(r, at) for w, c in zip(share, parts))  # noqa: E731
    raw = np.column_stack([r for r, _ in fits])
    return raw, dict(rounds=max(i["rounds"] for _, i in fits), valid=S.grouped_nll(y[rows], curves(rows, times), times), picked=share.max(), curves=curves)


MODELS = dict(library=fit_library, aft_folds=fit_aft_folds, mixture=fit_mixture, rotate=fit_rotate, refit=fit_refit, blend=fit_blend, sksurv=fit_sksurv, repleaf=fit_repleaf, hazard=fit_hazard, timed=fit_timed, two_heads=fit_two_heads, xgboost=fit_xgboost, catboost=fit_catboost, ridge=fit_ridge, pick=fit_pick)


def run(family, p, X, cat, y, ntr, nva, seed):
    """All scores of one model on one split. Times are divided by their median, because XGBoost's AFT starts near time 1."""
    y = y / np.median(np.abs(y[:ntr]))
    raw, info = MODELS[family](p, X, cat, y, ntr, nva, seed)
    if not np.isfinite(raw).all():
        raise FloatingPointError("scores are not finite")
    tr, va, te = np.arange(ntr), np.arange(ntr, ntr + nva), np.arange(ntr + nva, len(y))
    times = S.horizons(y[tr])
    ph = "curves" not in info
    curves = info.get("curves", lambda rows, at: S.breslow_curves(y[tr], raw[tr], raw[rows], at))
    own = curves(te, times)
    if family == "library" and p.get("n_folds") is not None:
        main, b = own, 1.0  # these validation rows already helped fit the model
    else:
        main, b = S.recalibrate(curves(va, times), own, y[tr], y[va], times)
    risk = raw[te] if raw.ndim == 1 else None
    if raw.ndim > 1 or info.get("either"):  # curves that cross have no single score
        everyone = curves(tr, times).mean(0)
        if risk is None or concordance_index(y[va], expected_rank(curves(va, times), times, everyone)) > concordance_index(y[va], raw[va]):
            risk = expected_rank(own, times, everyone)
    out = S.evaluate(y[tr], y[va], y[te], risk, own, main, times)
    if ph:
        out["ibs_law"] = S.brier(y[tr], y[te], S.law_curves(y[tr], raw[tr], y[va], raw[va], raw[te], times), times)
    return {**out, "slope": b, "valid": float(info["valid"]), "rounds": float(info["rounds"]), **{k: float(info[k]) for k in info if k in ("theta", "sigma", "picked", "second") or k.startswith("picked_")}}


__all__ = ["MODELS", "concordance_index", "multiclass_module", "run"]
