"""ctypes front end of the research trainer in ``lab.cpp`` (experiments only)."""
from __future__ import annotations

import ctypes
import platform
import subprocess
import time
from pathlib import Path
from hashlib import blake2b
from statistics import NormalDist

import numpy as np

#: name -> default. The order defines the C++ enum, so there is one source of truth.
PARAMS: dict[str, float] = {
    "seed": 0, "rounds": 2000, "patience": 100, "lr": 0.05, "num_leaves": 31, "max_depth": -1,
    "min_data": 20, "min_hess": 0.0, "l2": 1.0, "max_bins": 254, "subsample": 1.0, "bag_temp": 0.0,
    "colsample_tree": 1.0, "colsample_node": 1.0, "symmetric": 0, "nan_learn": 0,
    "random_strength": 0.0, "rs_decay": 0.0, "path_smooth": 0.0,
    "cat_smooth": 10.0, "cat_min_group": 100, "cat_max": 32, "cat_l2": 0.0,
    # leaf: 0 constant, 1 ridge on all numeric columns, 2 ridge on the columns of the leaf's path
    "leaf": 0, "l2_lin": 1.0, "lin_scale": 0, "lin_select": 0, "lin_margin": 0.0, "lin_shrink": 1.0,
    "lin_max_feats": 64, "min_linear": 10, "lin_rows_per_coef": 1.0, "loo": 0.0, "gain_linear": 0.0, "gain_l2": 20.0,
    "trend": 0.0, "z_clip": 0.0, "z_rank": 0,
    # rounds that fit one root ridge over all numeric columns at rate 1 before trees start
    "warm_linear": 0,
    # sparse projections of raw numeric columns; ob_num < 0 means a multiple of the column count
    "ob_num": 0, "ob_refresh": 1, "ob_nnz": 2, "ob_weights": 1, "ob_imp": 0, "ob_penalty": 0.0,
    # 0 linear, 1 linear/difference/product/ratio, 2 difference/product, 3 product/ratio
    "ob_ops": 0, "extra_trees": 0,
    # share of projections that subtract a category mean; number of category-pair columns per tree
    "ob_group": 0.0, "ob_cats": 0,
    # evolving pool: share of projections kept at a refresh (ranked by decayed gain)
    "ob_keep": 0.0, "ob_decay": 0.5,
    # one tree shape per round: 0 off, 1 uniform draw, 2 weighted by the share of out-of-bag signal,
    # 3 weighted by the out-of-bag loss decrease. Shapes: symmetric depth 6 | the arm itself | 8 leaves without pairs
    # symmetric trees: sorted-gradient category splits; price (in units of search noise) a node must
    # beat to leave the shared split of its level (< 0 = never), and rows per side of such an own split
    "sym_cat": 0, "dev_price": -1.0, "dev_min": 10,
    # numeric cuts on the values themselves: where in the empty gap the threshold sits (0 off = bin edge,
    # 1 middle, 2 random, 3 left end), and whether the best cut is searched again inside the two bins around it
    "thr_place": 0, "thr_exact": 0,
    # subtract this many times the gain a useless column of the same kind would reach by luck
    "gain_charge": 0.0,
    # split a node only if its best gain beats this many times what a free search finds in pure noise
    "min_evidence": 0.0,
    # weight of the training rows outside the sample when leaf values are computed (0 = sample only)
    "leaf_oob": 0.0,
    "mix": 0, "mix_floor": 0.1, "mix_halflife": 20,
    # linear rounds: read each column as the rank score of its bin; one such round every ``lin_every`` rounds at
    # rate ``lin_rate`` (besides ``warm_linear``); choose the step in {0, 1/8, 1/4, 1/2, 1} on rows outside the sample
    "lin_binned": 0, "lin_every": 0, "lin_rate": 0.25, "lin_step": 0,
    # accept a split (or a symmetric level) only if it lowers the loss on training rows outside the sample;
    # with ``honest_topk`` > 1 those rows also choose among the best splits of that many columns.
    # ``honest`` is the step at which leaf values are judged; ``honest_prune`` grows the whole tree first and then
    # cuts the branches that do not pay as a whole
    "honest": 0.0, "honest_topk": 1, "honest_prune": 0,
    # a pair column is missing where one of its parents is
    "ob_nan": 0,
    # ideas from neural-network optimisers, one step being one tree:
    # clip regression gradients for the split search only, at this many robust standard deviations
    "clip": 0.0,
    # shrink a leaf by its signal-to-noise ratio t^2 / (t^2 + leaf_snr); weigh the nodes of a symmetric level by 1 / noise
    "leaf_snr": 0.0, "sym_norm": 0,
    # Nesterov look-ahead (the effective rate is lr / (1 - momentum)); pull towards the initial score by lr * decay per round
    "momentum": 0.0, "decay": 0.0,
    # predict with the average of the iterates, weighted towards the last 1 / (avg + 1) of them
    "avg": 0.0,
    # when validation stalls, return to the best round and continue at ``anneal`` times the rate, ``anneal_times`` times
    "anneal": 0.0, "anneal_times": 2,
    # after each tree, boost again on this many random trees that are at least ``recycle_lag`` rounds old
    "recycle": 0, "recycle_lag": 50,
    # bend the grown tree: starting width of every numeric split as a share of the column's bins (0 = hard splits),
    # Gauss-Newton steps on the cut and width of each node, and whether unseen rows choose between hard and bent
    # (``soft_cg`` conjugate-gradient steps solve the overlapping leaves together)
    "soft": 0.0, "soft_tune": 0, "soft_auto": 0, "soft_cg": 5,
    # component-wise linear steps before every tree (glmboost): how many, at which rate, whether a column may also enter
    # through its rank, and whether the pair columns of the round compete too
    "glm": 0, "glm_rate": 0.1, "glm_rank": 0, "glm_pairs": 0,
    # share of a column's whole effect that its line must carry before the line is used (0 = no test)
    "glm_pure": 0.0,
    # grow the tree on what is left after the full lines although only ``glm_rate`` of them is added
    "glm_full": 0,
    # one ridge over all columns before each tree instead (2 = refuse columns whose effect next to the others is bent)
    "glm_joint": 0,
    # lines inside a node, taken out before its split is searched: how many per node, and the share test of ``glm_pure``
    "node_line": 0, "line_pure": 0.85,
    # generative trees: score each row by how well each class generates its columns, one column after another,
    # with ``gen_depth`` levels of earlier columns (0 = independent columns) and ``gen_orders`` column orders.
    # Boosting starts from the score (gen_start) and/or sees it as a column (gen_col; 2 adds log p(row))
    "gen_start": 0, "gen_col": 0, "gen_depth": 3, "gen_orders": 4, "gen_price": 1.0, "gen_smooth": 10.0,
    # share of the split score that asks how well a column separates the classes instead of how well it is generated;
    # one learned weight per column instead of one factor for the whole score
    "gen_disc": 0.0, "gen_weights": 1,
    # part of the starting score taken back every round, so that trees replace it where they have the rows to do so
    "gen_fade": 0.0,
    # part of the best single-model score that boosting starts from (a tree is never added at full strength either)
    "gen_share": 1.0,
    # a line's own step (0 = the learning rate) times its evidence, a rank score beside z, a veto when one cut of
    # the column explains more, and the deepest level that may take lines (-1 = all)
    "line_step": 0.0, "line_rank": 0, "line_veto": 0, "line_depth": -1,
    # cuts that are chosen for a change of slope too (2 = children get their slopes, cuts are chosen as before)
    "slope_split": 0, "slope_fee": 2.0, "slope_min": 10,
    # curves in the linear rounds: hinges per column; 0 = they compete one by one, 1 = line or line plus hinges as one step,
    # 2 = always the whole curve; price per parameter in noise units; ridge on the bends (share of the rows); noise units by
    # which one cut must beat the curve to refuse it (0 = no test); level means of categorical columns as steps
    "glm_hinge": 0, "glm_curve": 1, "glm_fee": 2.0, "glm_bend": 0.0, "glm_cut": 0.0, "glm_cat": 0,
    # the share test for whole curves (0 = as glm_pure); glm_pairs = 2 lets pair columns bend too
    "glm_bent": 0.0,
    # a curve stays only while its loss on rows outside the samples, summed over rounds with this memory, beats one cut and 8 steps
    "glm_duel": 0.0,
    # smooth start (lane smooth): boosting starts from a ridge on random Fourier features of the rank scores of the numeric
    # columns. ``sm_start`` = number of folds (0 off; a training row is scored by the fold model that never saw its label;
    # 1 = scored in-sample, a dishonest control), ``sm_feats`` features, ``sm_metric`` 0 one bandwidth for all columns /
    # 1 one scale per column / 2 a full matrix, both learned from the gradients of the fitted surface in ``sm_iters`` passes;
    # ``sm_kernel`` 1 = ridge on the scores themselves (linear control); ``sm_trust`` 1 = one factor learned on the
    # out-of-fold loss; ``sm_share`` part of the trusted score that boosting starts from
    "sm_start": 0, "sm_feats": 300, "sm_metric": 1, "sm_iters": 2, "sm_kernel": 0, "sm_trust": 1, "sm_share": 1.0,
    # ``sm_metric`` 3 = the better of 1 and 2 by leave-one-out inside each fold. ``sm_race`` 1: boosting starts from the
    # prior; every round one line on the cross-fitted smooth score (at ``sm_rate`` times the learning rate) runs against
    # the tree of that round, and the one with the lower loss on the training rows outside the sample is taken
    # ``sm_edge``: the line must lower that loss by (1 + sm_edge) times what the tree does
    "sm_race": 0, "sm_rate": 1.0, "sm_edge": 0.0,
    # Classes (lane classes). ``sm_logit`` k > 0: inside each fold model the random features are refitted as a penalised
    # logistic / multinomial model, k bounded-curvature steps per penalty of a path, the penalty chosen by three inner folds
    # of the fold model's own rows; scores are then log-odds instead of clipped least-squares shares. ``sm_col`` 1: the
    # cross-fitted scores are also columns for the trees and lines; 2: columns only, no race and no start
    "sm_logit": 0, "sm_col": 0,
    # ``sm_pick`` 1 (with ``sm_metric`` 3): each metric is learned on one half of the fold model's rows and judged by the
    # leave-one-out error of the other half; the winner is then learned on all of them. 0: both are learned and judged on
    # the same rows, which favours the full matrix. 2: as 1, and the halves change places (both judgements are added)
    "sm_pick": 0,
    # ``sm_center`` 1: the mean of each fold model (which falls when the labels of the fold it did not see rise) is replaced
    # by the mean of all training rows, so that score - prior of a training row carries nothing of its own fold's labels
    "sm_center": 0,
    # part of the kept pool (inside ``ob_keep``) reserved for pairs that the linear rounds use (``glm_pairs``), ranked by what
    # the line gains on rows outside the sample; a place is held only while that gain is ``ob_z`` standard errors above zero
    "ob_lines": 0.0, "ob_z": 0.0,
    # a tree in which no column stands out for ``slope_split`` tries one drawn by importance (1 = classes only, 2 = every task)
    "slope_draw": 0,
    # which categorical columns deserve set splits (needs ``sym_cat`` in symmetric trees). ``cat_trust`` > 0: a column whose level means lower
    # the error on rows of other folds by that many standard errors, and by more than ranges of its codes do, may use levels of any size;
    # one without any such gain is cut like a number; the rest keeps ``cat_min_group``. ``cat_freq`` 1: the frequency of a level as a number
    "cat_trust": 0.0, "cat_freq": 0,
    # up to ``cross`` pairs or triples of columns, at least one of them categorical, become categorical columns: those whose cells explain, on rows
    # of other folds, most of what single columns leave over. Numeric columns enter in ``cross_num`` ranges (0 = categories only)
    "cross": 0, "cross_num": 6,
    # Found by the review of 2026-12-24. ``glm_exact`` 1: with classes, gradients after the full root lines are computed at the
    # shifted score, not by their first-order change (2 = after lines inside nodes too)
    "glm_exact": 0,
    # 1: with several classes K / (K - 1) scales the second derivative only, so that two classes step as in the binary task
    "mc_step": 0,
    # with classes: search the splits with one second derivative for all rows (leaf values keep the true ones); largest leaf value
    "flat_hess": 0, "leaf_clip": 0.0,
    # CatBoost's random strength: noise on the root of every cut's score, fading as the model grows
    "score_noise": 0.0,
    # a root line must gain this many times what the best of all columns gains by luck; root lines count as importance
    "glm_price": 0.0, "glm_imp": 0,
    # bins of a pair column at its quantiles where the equal-width grid would put too many rows into one cell
    "ob_edges": 0,
    # categorical columns of two levels are numbers (pairs, lines); columns with codes of 250 and more keep their frequent levels
    "cat_two": 0, "cat_many": 0,
    # symmetric trees: a pair column's split must beat the best split of a plain column on rows outside the sample too
    # (1 = level by level, 2 = by a running sum); lines in the leaves as well; lines inside nodes stay flat outside the node's range,
    # and their ridge is worth as many rows whatever the width of the column in the node
    "ob_honest": 0, "leaf_line": 0, "line_clip": 0, "line_scale": 0,
    # numeric columns of 4 to 250 values with 20 rows each on average enter a second time as categories
    "num_cat": 0,
    # ordered statistics of categorical columns: 1 = single columns, 2 = also up to ts_most crosses; every tree uses one permutation
    "ts": 0, "ts_perms": 4, "ts_most": 10,
    # with classes: the ridge of trees and level sets shrinks with the mean second derivative (by 64 times at most), so that it keeps
    # its worth in rows: 1 = what it is worth in the first round, 2 = what it would be worth with two classes of equal size
    "l2_rows": 0,
    "cat_shuffle": 0, "miss_alone": 0, "cat_all": 0, "dir_learn": 0, "line_sum": 0,
    "keep_last": 0,
}
GEN_FOLDS = 5


def build(workdir: str | Path, source: str | None = None) -> ctypes.CDLL:
    """Compile ``lab.cpp`` with the parameter enum generated from :data:`PARAMS`."""
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    src = source if source is not None else (Path(__file__).parent / "lab.cpp").read_text()
    enum = "".join(f"  {k.upper()} = {i},\n" for i, k in enumerate(PARAMS))
    (work / "lab_gen.cpp").write_text(src.replace("//@ENUM@", enum))
    lib = work / "liblab.so"
    # One instruction set for all x86 machines: with "native" the same setting rounded differently on another Kaggle CPU.
    march = "haswell" if platform.machine() in ("x86_64", "AMD64") else "native"
    subprocess.run(["g++", "-O3", f"-march={march}", "-ffast-math", "-fno-finite-math-only", "-std=c++17",
                    "-shared", "-fPIC", str(work / "lab_gen.cpp"), "-o", str(lib)], check=True)
    dll = ctypes.CDLL(str(lib))
    dll.lab_fit.restype = ctypes.c_int
    dll.lab_gen.restype = ctypes.c_double
    return dll


def _ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def gen_codes(X, cat, n_train, bins=8):
    """At most 16 values per column: quantile bins or frequent categories, missing or unseen last."""
    code, size = np.zeros(X.shape[::-1], np.uint8), np.zeros(X.shape[1], np.int32)
    for j, x in enumerate(X.T):
        seen = x[:n_train][~np.isnan(x[:n_train])]
        if cat[j]:
            values, count = np.unique(seen, return_counts=True)
            values = np.sort(values[np.argsort(-count, kind="stable")[:14]])
            at = np.searchsorted(values, x).clip(0, max(len(values) - 1, 0))
            c = np.where(np.isin(x, values), at, len(values))
            size[j] = len(values) + 1
        else:
            cuts = np.unique(np.quantile(seen, np.arange(1, bins) / bins)) if len(seen) else np.zeros(0)
            c = np.where(np.isnan(x), len(cuts) + 1, np.searchsorted(cuts, x))
            size[j] = len(cuts) + 2
        code[j] = c
    return code, size


def _weigh(Z, y, base, task, center, lam, steps=12):
    """Weight of every column, by the loss of the task, pulled towards ``center``; Z is (C, d, n), base (C,)."""
    d = Z.shape[1]
    w = np.full(d, center)
    if task == "regression":
        A = Z[0] @ Z[0].T
        return np.linalg.solve(A + lam * np.eye(d), Z[0] @ (y - base[0]) + lam * w)
    for _ in range(steps):
        f = base[:, None] + np.einsum("cdn,d->cn", Z, w)
        if task == "binary":
            p = 1 / (1 + np.exp(-f[0]))
            grad, hess = Z[0] @ (p - y), (Z[0] * (p * (1 - p))) @ Z[0].T
        else:
            f = f - f.max(axis=0)
            p = np.exp(f) / np.exp(f).sum(axis=0)
            mean = np.einsum("cdn,cn->dn", Z, p)
            grad = mean.sum(axis=1) - Z[y.astype(int), :, np.arange(len(y))].sum(axis=0)
            hess = sum((z * q) @ z.T for z, q in zip(Z, p)) - mean @ mean.T
        step = np.linalg.solve(hess + lam * np.eye(d), grad + lam * (w - center))
        w = w - step * min(1.0, 2.0 / max(np.abs(step).max(), 1e-12))
        if np.abs(step).max() < 1e-5:
            break
    return w


def _loss(f, y, task):
    if task == "regression":
        return np.mean((f[0] - y) ** 2)
    if task == "binary":
        return np.mean(np.logaddexp(0, f[0]) - y * f[0])
    f = f - f.max(axis=0)
    return np.mean(np.log(np.exp(f).sum(axis=0)) - f[y.astype(int), np.arange(len(y))])


def generate(dll, X, y, cat, n_train, task, n_classes, seed, depth, orders, price, smooth, disc, weights):
    """Starting scores ``(C, R)`` and log p(row), none of which saw the label of its own row.

    ``R`` counts every row after the training rows once per fold model (see ``lab_gen``).
    """
    n, d = X.shape
    code, size = gen_codes(X, cat, n_train)
    own = y[:n_train]
    if task == "regression":  # ranges of the target serve as classes for the split search only
        label = np.unique(np.searchsorted(np.unique(np.quantile(own, np.arange(1, 6) / 6)), own), return_inverse=True)[1]
    else:
        label = own.astype(int)
    c = max(int(label.max()) + 1, 2 if task != "multiclass" else n_classes)
    order = np.random.default_rng(seed).permutation(n_train)
    fold = np.empty(n_train, np.int32)
    fold[order[np.argsort(label[order], kind="stable")]] = np.arange(n_train) % GEN_FOLDS  # stratified
    label = np.ascontiguousarray(np.r_[label, np.zeros(n - n_train, int)], np.int32)
    C = c if task == "multiclass" else 1
    if task == "multiclass" and c == 2:
        raise ValueError("two classes are a binary task")
    m = n - n_train
    R = n_train + GEN_FOLDS * m
    Z, rare = np.zeros((C, d, R), np.float32), np.zeros(R)
    i32, u8, f64 = ctypes.c_int32, ctypes.c_uint8, ctypes.c_double
    leaves = dll.lab_gen(_ptr(code, u8), _ptr(size, i32), _ptr(cat, u8), _ptr(label, i32), _ptr(fold, i32), n_train, n, d, c, GEN_FOLDS, int(depth),
                         int(orders), 16, f64(price), f64(smooth), f64(seed), _ptr(y, f64) if task == "regression" else None, f64(disc), _ptr(Z, ctypes.c_float), _ptr(rare, f64))
    Z = Z.astype(np.float64)
    if task == "regression":
        base = np.array([own.mean()])
    else:
        q = np.log((np.bincount(label[:n_train], minlength=c) + 1.0) / (n_train + c))
        base = q if C > 1 else q[1:] - q[:1]
    # Columns that say the same thing count their evidence twice: one factor for all, then one weight per column.
    total = Z[:, :, :n_train].sum(axis=1)
    grid = np.r_[0.0, np.geomspace(0.03, 8.0, 32)]  # above 1 where the leaves were shrunk hard
    losses = [_loss(base[:, None] + b * total, own, task) for b in grid]
    b = grid[int(np.argmin(losses))]
    if not weights:
        return base[:, None] + b * Z.sum(axis=1), rare, b, leaves
    lam = (min(losses) if task == "regression" else 1.0) / 0.3**2  # weights differ from the common factor by about 0.3
    start = np.zeros((C, R))
    for q in range(GEN_FOLDS):  # the weights of a row did not see its label either
        rows = np.flatnonzero(fold != q)
        w = _weigh(Z[:, :, rows], own[rows], base, task, b, lam)
        see = np.r_[np.flatnonzero(fold == q), np.arange(n_train + q * m, n_train + (q + 1) * m)]
        start[:, see] = np.einsum("cdn,d->cn", Z[:, :, see], w)
    return base[:, None] + start, rare, b, leaves


SM_BANDS = (0.4, 0.8, 1.6)            # bandwidth as a multiple of the root-mean-square length of a score vector
SM_LAMS = np.geomspace(1e-4, 1e2, 13)  # penalty as a multiple of the mean eigenvalue
_SM_MEMO: list = []
SM_LOGIT_LAMS = np.geomspace(10.0, 1e-3, 9)  # penalties of the logistic refit, strong to weak, as multiples of the mean curvature bound
_SM_U = np.linspace(0.0005, 0.9995, 2000)
_SM_Z = np.array([NormalDist().inv_cdf(u) for u in _SM_U])


def _sm_scores(Xn, n_train):
    """Normal score of the rank among the training rows, clipped at 3; missing values sit at the median (0)."""
    Z = np.zeros(Xn.shape)
    for j, x in enumerate(Xn.T):
        seen = np.sort(x[:n_train][~np.isnan(x[:n_train])])
        if len(seen) < 2 or seen[0] == seen[-1]:
            continue
        u = (np.searchsorted(seen, x, "left") + np.searchsorted(seen, x, "right")) / 2 / len(seen)
        Z[:, j] = np.where(np.isnan(x), 0.0, np.clip(np.interp(u, _SM_U, _SM_Z), -3, 3))
    return Z


def _sm_ridge(P, Y):
    """Ridge of Y (n, C) on P (n, m) for every penalty of the grid: leave-one-out error of the best, and its weights."""
    e, V = np.linalg.eigh(P.T @ P)
    e = np.maximum(e, 0)
    PV = P @ V
    B, Q, best = PV.T @ Y, PV ** 2, (np.inf, None)
    for lam in SM_LAMS * max(e.sum() / len(e), 1e-12):
        inv = 1.0 / (e + lam)
        res = (Y - PV @ (inv[:, None] * B)) / np.maximum(1 - Q @ inv, 1e-9)[:, None]  # exact for every penalty > 0, also with fewer rows than features
        loo = float(np.mean(res ** 2))
        if loo < best[0]:
            best = (loo, V @ (inv[:, None] * B))
    return best


def _sm_logistic(feat, Z, T, steps, seed):
    """Penalised logistic (two classes) or multinomial model of the indicators T (n, C) on ``feat(Z)``; returns the score function.

    Steps with a fixed bound on the curvature (Boehning 1992: a quarter of the Gram matrix for two classes, half of it for
    more), doubled so that weights and intercepts move together; one eigen-decomposition serves every penalty and class.
    The penalty path runs from strong to weak with warm starts; where to stop is chosen by the log loss of three inner folds
    of these rows, then the same path is run on all of them. A row outside ``Z`` takes part in nothing.
    """
    n, C = T.shape
    P = feat(Z)
    m0 = P.mean(axis=0)
    e, V = np.linalg.eigh((P - m0).T @ (P - m0))
    e = np.maximum(e, 0)
    PV = (P - m0) @ V
    Y = T[:, 1:] if C == 2 else T
    bnd = 0.5 if C == 2 else 1.0
    q = np.clip(Y.mean(axis=0), 1e-6, 1 - 1e-6)
    b0 = np.log(q / (1 - q)) if C == 2 else np.log(q)

    def prob(z):
        if C == 2:
            return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def path(rows, held, upto):
        """Weights after ``upto`` penalties fitted on ``rows``, and the summed log loss of ``held`` after each of them."""
        U, b, A, Yr, out = np.zeros((len(e), Y.shape[1])), b0.copy(), PV[rows], Y[rows], []
        for rel in SM_LOGIT_LAMS[:upto]:
            lam = rel * bnd * max(e.mean(), 1e-12) * len(rows) / n
            for _ in range(steps):
                R = prob(A @ U + b) - Yr
                U -= (A.T @ R + lam * U) / (bnd * e + lam)[:, None]
                b -= R.mean(axis=0) / bnd
            if held is not None:
                p = prob(PV[held] @ U + b)
                out.append(-np.log(np.maximum(np.where(Y[held] > 0, p, 1 - p) if C == 2 else p[Y[held] > 0], 1e-12)).sum())
        return U, b, np.array(out)

    inner = np.random.default_rng([seed, 13]).permutation(n) % 3
    cv = sum(path(np.flatnonzero(inner != j), np.flatnonzero(inner == j), len(SM_LOGIT_LAMS))[2] for j in range(3))
    U, b, _ = path(np.arange(n), None, int(np.argmin(cv)) + 1)
    W = V @ U

    def f(A):
        z = (feat(A) - m0) @ W + b
        return np.column_stack([np.zeros(len(z)), z]) if C == 2 else z
    return f


def _sm_fit(Z, T, m, metric, iters, linear, seed, cap=2000, score=False, logit=0, pick=0):
    """Fit targets T (n, C) on scores Z (n, d); returns the prediction function.

    Bandwidth, penalty and metric are chosen by the closed-form leave-one-out error of these rows alone, so a
    row outside ``Z`` has no part in any choice. The metric is the average outer product of the gradients of
    the fitted surface (its diagonal for ``metric`` 1): columns, or directions, the surface does not move along shrink.
    """
    n, d = Z.shape
    rng = np.random.default_rng([seed, 11])
    mu = T.mean(axis=0)
    Y = T - mu
    if linear:
        if logit:
            return _sm_logistic(lambda A: A, Z, T, logit, seed)
        W = _sm_ridge(Z, Y)[1]
        return lambda A: A @ W + mu
    Om, ph, amp = rng.normal(size=(d, m)), rng.uniform(0, 2 * np.pi, m), np.sqrt(2.0 / m)
    arg = lambda A, L, c: (A @ L if L.ndim == 2 else A * L) @ Om / (c * np.sqrt(d)) + ph
    sub = np.sort(rng.permutation(n)[:cap])  # rows that choose; all rows fit
    if metric == 3 and pick:  # the better of the two metrics, each judged by rows that had no part in learning it
        half = np.random.default_rng([seed, 17]).permutation(n) % 2
        A, B = np.flatnonzero(half == 0), np.flatnonzero(half == 1)
        err = [0.0, 0.0]
        for A, B in ((A, B), (B, A))[:pick]:  # pick 2: also the other way round, which halves the noise of the judgement
            B = B if len(B) <= cap // 2 else np.sort(np.random.default_rng([seed, 19]).permutation(B)[:cap // 2])  # large tables: half the rows that choose, each way
            for k in (1, 2):
                L, c = _sm_fit(Z[A], T[A], m, k, iters, 0, seed, cap // 2, True, -1)[2]
                err[k - 1] += min(_sm_ridge(amp * np.cos(arg(Z[B], L, cc)), Y[B])[0] for cc in SM_BANDS)
        return _sm_fit(Z, T, m, 1 + int(err[1] < err[0]), iters, 0, seed, cap, score, logit)
    if metric == 3:  # the better of the two metrics, judged by the rows of this fit alone
        both = min((_sm_fit(Z, T, m, k, iters, 0, seed, cap, True, -1 if logit else 0) for k in (1, 2)), key=lambda t: t[0])
        if logit:  # the metric was chosen by least squares; the winner's features are refitted
            L, c = both[2]
            both = (both[0], _sm_logistic(lambda A: amp * np.cos(arg(A, L, c)), Z, T, abs(logit), seed), both[2])
        return both if score else both[1]
    L, best = np.ones(d), None
    for it in range(iters + 1):
        loo, W, c = min(((*_sm_ridge(amp * np.cos(arg(Z[sub], L, c)), Y[sub]), c) for c in SM_BANDS), key=lambda t: t[0])
        if best is not None and loo >= best[0]:
            break
        best = (loo, L, c)
        if metric == 0 or it == iters:
            break
        S, back = -amp * np.sin(arg(Z[sub], L, c)), Om.T / (c * np.sqrt(d))
        G = [(S * w) @ back for w in W.T]  # gradient of each target's surface with respect to the scaled scores
        if metric == 1:
            M = sum(((g * L) ** 2).mean(axis=0) for g in G)
            L = np.sqrt(M * d / max(M.sum(), 1e-300))
        else:
            Lm = L if L.ndim == 2 else np.diag(L)
            M = sum((g @ Lm).T @ (g @ Lm) for g in G)
            e, V = np.linalg.eigh(M * d / max(np.trace(M), 1e-300))
            L = (V * np.sqrt(np.maximum(e, 0))) @ V.T
    loo, L, c = best
    if logit < 0:  # only the choice is wanted
        return loo, None, (L, c)
    if logit:
        f = _sm_logistic(lambda A: amp * np.cos(arg(A, L, c)), Z, T, logit, seed)
        return (loo, f, (L, c)) if score else f
    W = _sm_ridge(amp * np.cos(arg(Z, L, c)), Y)[1]
    f = lambda A: amp * np.cos(arg(A, L, c)) @ W + mu
    return (loo, f) if score else f


def smooth_scores(X, y, cat, n_train, task, n_classes, seed, folds, feats=300, metric=1, iters=2, linear=0, logit=0, pick=0, center=0):
    """Scores ``(C, n)`` of the smooth model in the units boosting works in, and the fold of every training row.

    A training row is scored by the model of the folds it is not in; rows after the training rows by the mean of
    the fold models. Labels after ``n_train`` are never read. ``folds`` 1 scores every row in-sample (control).
    """
    own, K = y[:n_train], max(int(folds), 1)
    key = (blake2b(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(own).tobytes() + bytes(cat)).digest(), n_train, task, n_classes, seed, K, feats, metric, iters, linear)
    logit = 0 if task == "regression" else int(logit)
    pick = int(pick) if int(metric) == 3 and not linear else 0
    center = int(center) if K > 1 else 0
    if logit or pick or center:
        key = (*key, logit, pick, center)
    for old in _SM_MEMO:  # several arms of one benchmark share the scores
        if old[0] == key:
            return old[1].copy(), old[2]
    Z = _sm_scores(X[:, np.flatnonzero(np.asarray(cat) == 0)], n_train)
    T = own[:, None] if task == "regression" else np.eye(2 if task == "binary" else n_classes)[own.astype(int)]
    fold = np.random.default_rng([seed, 7]).permutation(n_train) % K
    P = np.zeros((len(X), T.shape[1]))
    for q in range(K):
        rows = np.flatnonzero(fold != q) if K > 1 else np.arange(n_train)
        f = _sm_fit(Z[rows], T[rows], int(feats), int(metric), int(iters), int(linear), seed, logit=logit, pick=pick)
        held = np.flatnonzero(fold == q)
        back = 0.0
        if center:  # in the units of the fit: shares or values, or log-odds after the logistic refit
            m1, m0 = (np.clip(t.mean(axis=0), 1e-6, 1 - 1e-6) if task != "regression" else t.mean(axis=0) for t in (T, T[rows]))
            back = m1 - m0 if not logit else np.log(m1 / m0) if task == "multiclass" else np.array([0.0, np.log(m1[1] / m1[0]) - np.log(m0[1] / m0[0])])
        P[held] = f(Z[held]) + back
        P[n_train:] += (f(Z[n_train:]) + back) / K
    if task == "regression":
        g = np.ascontiguousarray(P.T)
    elif logit:  # already log-odds
        g = np.clip(P[:, 1] - P[:, 0], -12, 12)[None] if task == "binary" else np.ascontiguousarray(np.maximum(P - P.max(axis=1, keepdims=True) - np.log(np.exp(P - P.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)), -12).T)
    else:
        P = np.clip(P, 0.02, 0.98)  # least-squares class shares, read as probabilities
        g = np.log(P[:, 1] / (1 - P[:, 1]))[None] if task == "binary" else np.ascontiguousarray((np.log(P) - np.log(P.sum(axis=1, keepdims=True))).T)
    _SM_MEMO.append((key, g.copy(), fold))
    del _SM_MEMO[:-6]
    return g, fold


def smooth_start(X, y, cat, n_train, task, n_classes, cfg):
    """Starting scores ``(C, n)`` = prior + trust * share * (smooth score - prior), and the trust factor."""
    if not (np.asarray(cat) == 0).any():
        return None, 0.0
    g, _ = smooth_scores(X, y, cat, n_train, task, n_classes, int(cfg["seed"]), cfg["sm_start"], cfg["sm_feats"], cfg["sm_metric"], cfg["sm_iters"], cfg["sm_kernel"], cfg["sm_logit"], cfg["sm_pick"], cfg["sm_center"])
    own = y[:n_train]
    if task == "regression":
        prior = np.array([own.mean()])
    elif task == "binary":
        q = min(max(own.mean(), 1e-6), 1 - 1e-6)
        prior = np.array([np.log(q / (1 - q))])
    else:
        prior = np.log((np.bincount(own.astype(int), minlength=n_classes) + 1e-3) / n_train)
    move = g - prior[:, None]
    grid = np.r_[0.0, np.geomspace(0.05, 2.0, 30)] if cfg["sm_trust"] and not cfg["sm_race"] and cfg["sm_col"] < 2 else np.array([1.0])
    b = float(grid[int(np.argmin([_loss(prior[:, None] + t * move[:, :n_train], own, task) for t in grid]))])
    return np.ascontiguousarray(prior[:, None] + (1.0 if cfg["sm_race"] else cfg["sm_share"]) * b * move), b


CAT_FOLDS, CAT_FEW = 5, 8


def _codes(x, n_train, most):
    """Codes 0.. of the ``most`` most frequent training levels, one more code for other and missing values; the number of codes."""
    v, count = np.unique(x[:n_train][~np.isnan(x[:n_train])], return_counts=True)
    v = np.sort(v[np.argsort(-count, kind="stable")[:most]])
    if len(v) == 0:
        return np.zeros(len(x), np.int64), 1
    at = np.searchsorted(v, x).clip(0, len(v) - 1)
    return np.where(v[at] == x, at, len(v)), len(v) + 1


def _ranges(x, n_train, parts):
    """The same for a number: ranges with equal numbers of training rows, one more code for missing values."""
    seen = x[:n_train][~np.isnan(x[:n_train])]
    cuts = np.unique(np.quantile(seen, np.arange(1, parts) / parts)) if len(seen) else np.zeros(0)
    return np.where(np.isnan(x), len(cuts) + 1, np.searchsorted(cuts, x)), len(cuts) + 2


TS_ROWS, TS_COLUMNS, TS_CROSSED = (1.0, 3.0, 10.0, 30.0, 100.0), 60, 40


def _before(key, T, order):
    """Sum of the targets and number of the rows with the same key: before the row in ``order`` for training rows, all of them for later rows."""
    n = len(T)
    s = order[np.argsort(key[order], kind="stable")]
    k, c, at = key[s], np.cumsum(T[s], axis=0) - T[s], np.arange(n)
    start = np.maximum.accumulate(np.where(np.r_[True, k[1:] != k[:-1]], at, 0))
    sums, count = np.zeros((len(key), T.shape[1])), np.zeros(len(key))
    sums[s], count[s] = c - c[start], at - start
    size = int(key.max()) + 1
    sums[n:] = np.column_stack([np.bincount(key[:n], t, size) for t in T.T])[key[n:]]
    count[n:] = np.bincount(key[:n], minlength=size)[key[n:]]
    return sums, count


def _ordered(key, T, order, prior, rows):
    sums, count = _before(key, T, order)
    return (sums + rows * prior) / (count + rows)[:, None]


def ordered_statistics(X, y, cat, n_train, task, n_classes, seed, perms, most):
    """Mean target of the rows with the same level, from rows that come earlier in a random order; for later tables from all training rows.

    No statistic contains the label of its own row, so its squared error on the training rows is an honest one. That error picks the weight
    of the prior, the columns that enter, and up to ``most`` crosses. A cross starts from what its parts say, alone or added up, and enters
    only if it beats that. Returns the columns, one block per permutation, their states (4 + permutation) and the members of each statistic.
    """
    n, own = n_train, y[:n_train]
    if task == "regression":
        T = ((own - own.mean()) / max(own.std(), 1e-300))[:, None]
    else:
        T = own[:, None].astype(float) if task == "binary" else np.eye(n_classes)[own.astype(int)]
    rng = np.random.default_rng([seed, 31])
    orders = [rng.permutation(n) for _ in range(int(perms))]
    mean = np.broadcast_to(T.mean(axis=0), (len(X), T.shape[1]))
    z = lambda u: u.sum() / max(np.sqrt(((u - u.mean()) ** 2).sum()), 1e-300)  # noqa: E731

    def error(a):
        return ((T - a[:n]) ** 2).sum(axis=1)

    def build(key, priors):
        parts, best = [_before(key, T, o) for o, _ in zip(orders, priors)], None
        for rows in TS_ROWS:
            a = [(s + rows * p) / (c + rows)[:, None] for (s, c), p in zip(parts, priors)]
            e = np.mean([error(v) for v in a], axis=0)
            if best is None or e.sum() < best[0].sum():
                best = e, a
        return best

    def start(a, b):
        """What two statistics say together without their cross: the better one, or their sum."""
        both = [u + v - mean for u, v in zip(a, b)]
        if task != "regression":
            both = [np.clip(u, 0, 1) for u in both]
        return min((a, b, both), key=lambda q: error(q[0]).sum())

    single, found = {}, []
    for j in np.flatnonzero(cat):
        c, k = _codes(X[:, j], n, n)
        key = np.where(np.isnan(X[:, j]) | (c < k - 1), c, k)  # a level never seen is not a missing one
        single[j] = (key, *build(key, [mean] * len(orders)), k - 1)
    keep = [((j,), a) for j, (_, e, a, k) in single.items() if k > 2 and z(error(mean) - e) > 2]
    if most:
        names = sorted(sorted(single, key=lambda j: single[j][1].sum())[:TS_CROSSED])

        def cross(members, key, a, tests):
            """The cross of ``members`` on the first permutation, if it says more than its parts."""
            prior = start(*a)
            _, key = np.unique(key, return_inverse=True)
            u = error(prior[0]) - build(key, prior[:1])[0]
            if z(u) > 1 + np.sqrt(2 * np.log(max(tests, 1))):
                return u.sum(), members, key, a

        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        for a, b in pairs:
            found.append(cross((a, b), single[a][0] * (int(single[b][0].max()) + 1) + single[b][0], (single[a][2], single[b][2]), len(pairs)))
        found = sorted((f for f in found if f), key=lambda f: -f[0])[:int(most)]
        found = [(gain, members, key, build(key, start(*a))[1]) for gain, members, key, a in found]
        for _, members, key, a in found[:]:  # a pair takes a third column if that says more still
            more = [cross(tuple(sorted((*members, j))), key * (int(single[j][0].max()) + 1) + single[j][0], (a, single[j][2]), len(found) * len(names)) for j in names if j not in members]
            more = [f for f in more if f and f[1] not in [m for _, m, *_ in found]]
            if more:
                gain, m, key, parts = max(more, key=lambda f: f[0])
                found.append((gain, m, key, build(key, start(*parts))[1]))
    # Too many: up to half of the places go to the best crosses, the others to the strongest columns.
    room = max(TS_COLUMNS // T.shape[1], 1)
    found = [(m, a) for _, m, _, a in sorted(found, key=lambda f: -f[0])]
    if len(keep) + len(found) > room:
        found = found[:max(room // 2, room - len(keep))]
        keep = sorted(sorted(keep, key=lambda q: single[q[0][0]][1].sum())[:room - len(found)])
    keep += found
    if not keep:
        return np.zeros((len(X), 0)), [], []
    return np.column_stack([a[p] for p in range(len(orders)) for _, a in keep]), [4 + p for p in range(len(orders)) for _ in range(len(keep) * T.shape[1])], [m for m, _ in keep]


def study_categories(X, y, cat, n_train, task, n_classes, seed, most, parts, smooth=10.0, levels=63, bar=1.0):
    """What the labels say about the categorical columns, judged only on rows whose labels made no part of the estimate.

    Returns per column the number of standard errors by which its level means lower the squared error next to all other columns
    (-inf where 8 ranges of the codes do better), and up to ``most`` crossed columns ``(n, m)`` with their members. A crossed column is a
    category: no statistic of the target enters a column, and labels after ``n_train`` are never read.
    """
    n, own = n_train, y[:n_train]
    if task == "regression":
        T = ((own - own.mean()) / max(own.std(), 1e-300))[:, None]
    else:
        T = own[:, None] if task == "binary" else np.eye(n_classes)[own.astype(int)]
    fold = np.random.default_rng([seed, 29]).permutation(n) % CAT_FOLDS
    folds = [(np.flatnonzero(fold != q), np.flatnonzero(fold == q)) for q in range(CAT_FOLDS)]
    z = lambda u: u.sum() / max(np.sqrt(((u - u.mean()) ** 2).sum()), 1e-300)  # noqa: E731

    def means(key, k, R, rows):
        w = np.bincount(key[rows], minlength=k) + smooth
        return np.column_stack([np.bincount(key[rows], r[rows], k) / w for r in R.T])

    # an additive fit of all columns without the fold: ``left`` is what it leaves over
    names = np.flatnonzero(cat)
    single = [_codes(X[:n, j], n, n) for j in names] + [_ranges(X[:n, j], n, 16) for j in np.flatnonzero(np.asarray(cat) == 0)]
    blocks = [_ranges(X[:n, j], n, CAT_FEW) for j in names]
    left, level, coded = [], np.zeros((len(names), n)), np.zeros((len(names), n))
    for use, held in folds:
        r, part = T - T[use].mean(axis=0), [0.0] * len(single)
        for _ in range(3):
            for i, (key, k) in enumerate(single):
                step = means(key, k, r, use)
                part[i] = part[i] + step
                r = r - step[key]
        left.append(r)
        for i in range(len(names)):  # the error without the column less the error with it
            full = r + part[i][single[i][0]]
            for out, e in ((level, part[i][single[i][0][held]]), (coded, means(*blocks[i], full, use)[blocks[i][0][held]])):
                out[i, held] = (e * (2 * full[held] - e)).sum(axis=1)
    score = np.zeros(X.shape[1])
    score[names] = [z(u) if u.sum() > v.sum() or k <= CAT_FEW + 1 else -np.inf for u, v, (_, k) in zip(level, coded, single)]
    cols = [j for j in range(X.shape[1]) if cat[j] or parts > 1] if most else []
    code = {j: _codes(X[:, j], n, levels) if cat[j] else _ranges(X[:, j], n, parts) for j in cols}

    def gain(key, k):
        out = np.zeros(n)
        for r, (use, held) in zip(left, folds):
            e = means(key, k, r, use)[key[held]]
            out[held] = (e * (2 * r[held] - e)).sum(axis=1)
        return out

    def join(members, rows):
        key = 0
        for j in members:
            key = key * code[j][1] + code[j][0][:rows]
        return key

    pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:] if cat[a] or cat[b]]
    found, rest = [], {j: gain(code[j][0][:n], code[j][1]) for j in cols}  # what the additive fit missed of a column is no cross
    for a, b in pairs:  # the bar grows with the number of pairs that luck can choose from
        u = gain(join((a, b), n), code[a][1] * code[b][1])
        one = max(rest[a], rest[b], key=np.sum)
        if z(u - one * (one.sum() > 0)) > bar + np.sqrt(2 * np.log(len(pairs))):
            found.append((u.sum(), (a, b)))
    found = sorted(found, key=lambda t: -t[0])[:int(most)]
    third = cols if len(cols) <= 40 else sorted({j for _, p in found for j in p})
    for _, pair in found[:]:  # a pair takes a third column if that explains more still
        v, key = np.unique(join(pair, n), return_inverse=True)
        u, best = gain(key, len(v)), None
        for j in third:
            if j not in pair:
                w = gain(key * code[j][1] + code[j][0][:n], len(v) * code[j][1])
                if z(w - u) > bar + np.sqrt(2 * np.log(len(found) * len(third))) and (best is None or w.sum() > best[0]):
                    best = (w.sum(), tuple(sorted((*pair, j))))
        if best and best[1] not in [m for _, m in found]:
            found.append(best)
    new = np.full((len(X), len(found)), np.nan)
    for i, (_, members) in enumerate(found):  # cells seen once are missing, like cells never seen
        key = join(members, len(X))
        v, count = np.unique(key[:n], return_counts=True)
        c, k = _codes(key.astype(float), n, min(250, int((count > 1).sum())))
        new[:, i] = np.where(c < k - 1, c, np.nan)
    return score, new, [m for _, m in found]


def prepare_categories(X, y, cat, n_train, task, n_classes, cfg):
    """New columns behind the old ones, and the state of every column: 0 number, 1 category, 2 also with small levels, 3 cut like a number."""
    score, new, members = study_categories(X, y, cat, n_train, task, n_classes, int(cfg["seed"]), cfg["cross"], int(cfg["cross_num"]))
    state, add, kind = cat.copy(), [new], [2] * new.shape[1]
    for j in np.flatnonzero(cat):
        c, k = _codes(X[:, j], n_train, n_train)
        good = score[j] >= cfg["cat_trust"] > 0
        if cfg["cat_trust"] > 0:
            state[j] = 2 if good else 3 if score[j] <= 0 and k > CAT_FEW + 1 else 1
        if good and np.nanmax(X[:n_train, j]) >= 250:  # the trainer cuts such a column like a number; its frequent levels join as a category
            c250, k250 = _codes(X[:, j], n_train, 250)
            add.append(np.where(c250 < k250 - 1, c250, np.nan)[:, None])
            kind.append(2)
        if cfg["cat_freq"] and k > CAT_FEW + 1:
            count = np.bincount(c[:n_train], minlength=k)
            add.append(np.where((c < k - 1) & (count[c] > 1), np.log1p(count[c]), 0.0)[:, None])  # seen once = never seen, or the row counts itself
            kind.append(0)
    return np.ascontiguousarray(np.column_stack([X, *add])), np.r_[state, np.array(kind, np.uint8)], members


def shuffle_codes(X, cat, seed):
    """One relabelling per split and column, including codes seen only outside training."""
    X = X.copy()
    for j in np.flatnonzero(cat):
        keep = ~np.isnan(X[:, j])
        if keep.any():
            codes = X[keep, j].astype(int)
            order = np.random.default_rng([seed, int(j)]).permutation(codes.max() + 1)
            X[keep, j] = order[codes]
    return X


def fit(dll, X, y, cat, n_train, n_valid, task, n_classes=1, **params) -> dict:
    """Fit on the first ``n_train`` rows, stop on the next ``n_valid``.

    Returns raw scores for valid+test at the best round, ``(n, K)``.
    """
    unknown = set(params) - set(PARAMS)
    if unknown:
        raise ValueError(f"unknown lab parameters: {sorted(unknown)}")
    cfg = {**PARAMS, **params}
    if cfg["mix"] > 1 and cfg["leaf_oob"] > 0:
        raise ValueError("mix credit needs rows the leaf values did not use")
    if cfg["leaf_snr"] > 0 and (cfg["leaf_oob"] > 0 or cfg["leaf"] > 0):
        raise ValueError("leaf_snr is defined for constant leaves fitted on the sample")
    clash = [k for k in ("leaf", "thr_place", "leaf_oob", "leaf_snr", "recycle", "mix", "loo", "path_smooth") if cfg[k] > 0]
    if cfg["soft"] > 0 and clash:
        raise ValueError(f"soft splits are not defined together with {clash}")
    clash = [k for k in ("soft", "trend", "clip", "honest", "leaf_oob", "recycle", "leaf_snr", "path_smooth", "loo") if cfg[k] > 0]
    if cfg["node_line"] > 0 and clash:
        raise ValueError(f"lines inside nodes are not defined together with {clash}")
    if (cfg["ob_honest"] or cfg["leaf_line"]) and (not cfg["symmetric"] or cfg["flat_hess"] or cfg["glm_exact"] or cfg["score_noise"] or cfg["slope_split"]):
        raise ValueError("ob_honest and leaf_line are defined for symmetric trees with plain Newton gains")
    if cfg["avg"] > 0 and (cfg["anneal"] > 0 or cfg["momentum"] > 0):
        raise ValueError("avg cannot be combined with anneal or momentum")
    if (cfg["honest"] or cfg["lin_step"] or cfg["soft_auto"] or cfg["glm"] or cfg["glm_joint"] or cfg["ob_honest"]) and (cfg["subsample"] >= 1 or cfg["bag_temp"] > 0):
        raise ValueError("honest, lin_step, soft_auto and glm need training rows outside the sample")
    p = np.array([float(cfg[k]) for k in PARAMS])
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    cat = np.ascontiguousarray(cat, dtype=np.uint8)
    if cfg["cat_shuffle"]:
        X = shuffle_codes(X, cat, int(cfg["seed"]))
    if cfg["cat_all"] and (cfg["cat_many"] or cfg["cat_two"] or cfg["dev_price"] >= 0):
        raise ValueError("cat_all needs original codes and shared splits")
    if (cfg["cat_all"] or cfg["dir_learn"] or cfg["line_sum"]) and not cfg["symmetric"]:
        raise ValueError("cat_all, dir_learn and line_sum need symmetric trees")
    n, d = X.shape
    k = n_classes if task == "multiclass" else 1
    if cfg["mc_step"] and cfg["recycle"]:
        raise ValueError("mc_step is not defined together with recycle")
    source, kinds = X, cat
    if cat.any() and (cfg["cat_two"] or cfg["cat_many"]):
        X, cat = X.copy(), cat.copy()
        for j in np.flatnonzero(cat):
            c, levels = _codes(X[:, j], n_train, n_train)
            if cfg["cat_two"] and levels <= 3:
                X[:, j], cat[j] = np.where(c < levels - 1, c, np.nan), 0
            elif cfg["cat_many"] and np.nanmax(X[:n_train, j]) >= 250:
                c, levels = _codes(X[:, j], n_train, 249)
                X[:, j] = np.where(c < levels - 1, c, np.nan)
    if cfg["num_cat"]:
        named = []
        for j in np.flatnonzero(cat == 0):
            c, levels = _codes(X[:, j], n_train, n_train)
            if 4 <= levels - 1 <= min(250, n_train / 20):
                named.append(np.where(c < levels - 1, c, np.nan))
        if named:
            X = np.ascontiguousarray(np.column_stack([X, *named]))
            cat = np.ascontiguousarray(np.r_[cat, np.ones(len(named), np.uint8)])
            d = X.shape[1]
    if cfg["l2_rows"] and cfg["recycle"]:
        raise ValueError("recycle does not know the ridge of l2_rows")
    if cfg["ts"] and kinds.any():
        if cfg["gen_start"] or cfg["gen_col"] or cfg["sm_start"] or cfg["cat_trust"] or cfg["cat_freq"] or cfg["cross"] or cfg["num_cat"]:
            raise ValueError("ts is not defined together with other columns made from the target")
        new, kind, _ = ordered_statistics(source, y, kinds, n_train, task, n_classes, int(cfg["seed"]), cfg["ts_perms"], cfg["ts_most"] if cfg["ts"] > 1 else 0)
        X = np.ascontiguousarray(np.column_stack([X, new]))
        cat = np.ascontiguousarray(np.r_[cat, np.array(kind, np.uint8)])
        d = X.shape[1]
    init, scale, gen_leaves, copies = None, 0.0, 0.0, 1
    given, crosses, state = d, [], cat
    if cat.any() and (cfg["cat_trust"] > 0 or cfg["cat_freq"] or cfg["cross"]):
        if cfg["gen_start"] or cfg["gen_col"]:
            raise ValueError("generative scores are not defined together with cat_trust, cat_freq or cross")
        X, cat, crosses = prepare_categories(X, y, cat, n_train, task, n_classes, cfg)
        d, state = X.shape[1], cat
    if cfg["gen_start"] or cfg["gen_col"]:
        if cfg["decay"] > 0:
            raise ValueError("decay pulls towards one score per class, not towards a starting score per row")
        start, rare, scale, gen_leaves = generate(dll, X, y, cat, n_train, task, n_classes, int(cfg["seed"]), *(cfg[f"gen_{q}"] for q in ("depth", "orders", "price", "smooth", "disc", "weights")))
        columns = start.T - (start.mean(axis=0)[:, None] if task == "multiclass" else 0.0)
        # rows after the training rows are predicted once per fold model and averaged below
        copies = GEN_FOLDS
        blocks = [np.arange(n_train)] + [np.arange(n_train, n_train + n_valid)] * copies + [np.arange(n_train + n_valid, n)] * copies
        where = [np.arange(n_train)] + [n_train + q * (n - n_train) + np.arange(n_valid) for q in range(copies)] + [n_train + q * (n - n_train) + np.arange(n_valid, n - n_train) for q in range(copies)]
        X, y = X[np.concatenate(blocks)], np.ascontiguousarray(y[np.concatenate(blocks)])
        start, columns, rare = (np.ascontiguousarray(a) for a in (start[:, np.concatenate(where)], columns[np.concatenate(where)], rare[np.concatenate(where)]))
        shape = (n_valid, n - n_train - n_valid)
        n, n_valid = len(y), n_valid * copies
        X = np.ascontiguousarray(X)
        if cfg["gen_start"]:
            prior = start[:, :n_train].mean(axis=1, keepdims=True)
            init = np.ascontiguousarray(prior + cfg["gen_share"] * (start - prior), np.float64)
        if cfg["gen_col"]:
            X = np.ascontiguousarray(np.column_stack([X, columns] + ([rare] if cfg["gen_col"] > 1 else [])))
            cat = np.ascontiguousarray(np.r_[cat, np.zeros(X.shape[1] - d, np.uint8)])
            d = X.shape[1]
    trust = 0.0
    if cfg["sm_start"]:
        if cfg["gen_start"] or cfg["gen_col"] or cfg["decay"] > 0 or cfg["gen_fade"] > 0:
            raise ValueError("the smooth start is not defined together with gen_start, gen_col, gen_fade or decay")
        if cfg["sm_race"] and (cfg["subsample"] >= 1 or cfg["bag_temp"] > 0):
            raise ValueError("sm_race needs training rows outside the sample")
        init, trust = smooth_start(X, y, cat, n_train, task, n_classes, cfg)
        if cfg["sm_col"] and init is not None:  # a training row's column value comes from the fold model that never saw it
            X = np.ascontiguousarray(np.column_stack([X, init.T]))
            cat = np.ascontiguousarray(np.r_[cat, np.zeros(X.shape[1] - d, np.uint8)])
            d = X.shape[1]
            if cfg["sm_col"] > 1:
                init = None
    out = np.zeros((k, n - n_train))
    curve = np.full(int(cfg["rounds"]), np.nan)
    info = np.zeros(28)
    imp = np.zeros(d)
    t = time.time()
    dbl = ctypes.c_double
    code = {"regression": 0, "binary": 1, "multiclass": 2}[task]
    dll.lab_fit(
        _ptr(X, dbl), _ptr(y, dbl), _ptr(cat, ctypes.c_uint8), n_train, n_valid,
        n - n_train - n_valid, d, k, code, _ptr(p, dbl), _ptr(out, dbl), _ptr(curve, dbl),
        _ptr(info, dbl), _ptr(imp, dbl), None if init is None else _ptr(init, dbl),
    )
    counts = ("levels", "miss_only", "miss_right", "all", "dir", "sum")
    if copies > 1:
        out = np.concatenate([a.reshape(k, copies, m).mean(axis=1) for a, m in zip(np.split(out, [n_valid], axis=1), shape)], axis=1)
    return {"split_counts": dict(zip(counts, map(int, info[22:28]))),
            "raw": out.T, "valid": info[0],
            "best_round": int(info[1]), "rounds": int(info[2]),
            "leaves": info[3], "oblique_share": info[4], "shapes": info[5:8].tolist(), "own_share": info[8], "linear_rounds": info[9], "refused": info[10], "stalls": int(info[11]), "bent": info[12], "sharp": info[13], "gone": info[14], "glm_kept": info[15], "node_lines": info[16], "slope_lines": info[17], "slope_splits": info[18], "curve_share": info[19], "level_share": info[20], "sm_trust": trust, "sm_rounds": info[21], "crosses": crosses, "cat_state": state[:given].tolist(), "gen_scale": float(scale), "gen_leaves": float(gen_leaves), "importance": imp, "curve": curve, "time": time.time() - t}
