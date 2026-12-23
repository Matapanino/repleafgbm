"""ctypes front end of the research trainer in ``lab.cpp`` (experiments only)."""
from __future__ import annotations

import ctypes
import platform
import subprocess
import time
from pathlib import Path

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
    if cfg["avg"] > 0 and (cfg["anneal"] > 0 or cfg["momentum"] > 0):
        raise ValueError("avg cannot be combined with anneal or momentum")
    if (cfg["honest"] or cfg["lin_step"] or cfg["soft_auto"] or cfg["glm"] or cfg["glm_joint"]) and (cfg["subsample"] >= 1 or cfg["bag_temp"] > 0):
        raise ValueError("honest, lin_step, soft_auto and glm need training rows outside the sample")
    p = np.array([float(cfg[k]) for k in PARAMS])
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    cat = np.ascontiguousarray(cat, dtype=np.uint8)
    n, d = X.shape
    k = n_classes if task == "multiclass" else 1
    init, scale, gen_leaves, copies = None, 0.0, 0.0, 1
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
    out = np.zeros((k, n - n_train))
    curve = np.full(int(cfg["rounds"]), np.nan)
    info = np.zeros(19)
    imp = np.zeros(d)
    t = time.time()
    dbl = ctypes.c_double
    code = {"regression": 0, "binary": 1, "multiclass": 2}[task]
    dll.lab_fit(_ptr(X, dbl), _ptr(y, dbl), _ptr(cat, ctypes.c_uint8), n_train, n_valid, n - n_train - n_valid,
                d, k, code, _ptr(p, dbl), _ptr(out, dbl), _ptr(curve, dbl), _ptr(info, dbl), _ptr(imp, dbl), None if init is None else _ptr(init, dbl))
    if copies > 1:
        out = np.concatenate([a.reshape(k, copies, m).mean(axis=1) for a, m in zip(np.split(out, [n_valid], axis=1), shape)], axis=1)
    return {"raw": out.T, "valid": info[0], "best_round": int(info[1]), "rounds": int(info[2]),
            "leaves": info[3], "oblique_share": info[4], "shapes": info[5:8].tolist(), "own_share": info[8], "linear_rounds": info[9], "refused": info[10], "stalls": int(info[11]), "bent": info[12], "sharp": info[13], "gone": info[14], "glm_kept": info[15], "node_lines": info[16], "slope_lines": info[17], "slope_splits": info[18], "gen_scale": float(scale), "gen_leaves": float(gen_leaves), "importance": imp, "curve": curve, "time": time.time() - t}
