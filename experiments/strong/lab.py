"""ctypes front end of the research trainer in ``lab.cpp`` (experiments only)."""
from __future__ import annotations

import ctypes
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
}


def build(workdir: str | Path, source: str | None = None) -> ctypes.CDLL:
    """Compile ``lab.cpp`` with the parameter enum generated from :data:`PARAMS`."""
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    src = source if source is not None else (Path(__file__).parent / "lab.cpp").read_text()
    enum = "".join(f"  {k.upper()} = {i},\n" for i, k in enumerate(PARAMS))
    (work / "lab_gen.cpp").write_text(src.replace("//@ENUM@", enum))
    lib = work / "liblab.so"
    subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-std=c++17",
                    "-shared", "-fPIC", str(work / "lab_gen.cpp"), "-o", str(lib)], check=True)
    dll = ctypes.CDLL(str(lib))
    dll.lab_fit.restype = ctypes.c_int
    return dll


def _ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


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
    if cfg["avg"] > 0 and (cfg["anneal"] > 0 or cfg["momentum"] > 0):
        raise ValueError("avg cannot be combined with anneal or momentum")
    if (cfg["honest"] or cfg["lin_step"] or cfg["soft_auto"]) and (cfg["subsample"] >= 1 or cfg["bag_temp"] > 0):
        raise ValueError("honest, lin_step and soft_auto need training rows outside the sample")
    p = np.array([float(cfg[k]) for k in PARAMS])
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    cat = np.ascontiguousarray(cat, dtype=np.uint8)
    n, d = X.shape
    k = n_classes if task == "multiclass" else 1
    out = np.zeros((k, n - n_train))
    curve = np.full(int(cfg["rounds"]), np.nan)
    info = np.zeros(15)
    imp = np.zeros(d)
    t = time.time()
    dbl = ctypes.c_double
    code = {"regression": 0, "binary": 1, "multiclass": 2}[task]
    dll.lab_fit(_ptr(X, dbl), _ptr(y, dbl), _ptr(cat, ctypes.c_uint8), n_train, n_valid, n - n_train - n_valid,
                d, k, code, _ptr(p, dbl), _ptr(out, dbl), _ptr(curve, dbl), _ptr(info, dbl), _ptr(imp, dbl))
    return {"raw": out.T, "valid": info[0], "best_round": int(info[1]), "rounds": int(info[2]),
            "leaves": info[3], "oblique_share": info[4], "shapes": info[5:8].tolist(), "own_share": info[8], "linear_rounds": info[9], "refused": info[10], "stalls": int(info[11]), "bent": info[12], "sharp": info[13], "gone": info[14], "importance": imp, "curve": curve, "time": time.time() - t}
