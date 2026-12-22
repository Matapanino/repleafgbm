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
    p = np.array([float(cfg[k]) for k in PARAMS])
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    cat = np.ascontiguousarray(cat, dtype=np.uint8)
    n, d = X.shape
    k = n_classes if task == "multiclass" else 1
    out = np.zeros((k, n - n_train))
    curve = np.full(int(cfg["rounds"]), np.nan)
    info = np.zeros(8)
    imp = np.zeros(d)
    t = time.time()
    dbl = ctypes.c_double
    code = {"regression": 0, "binary": 1, "multiclass": 2}[task]
    dll.lab_fit(_ptr(X, dbl), _ptr(y, dbl), _ptr(cat, ctypes.c_uint8), n_train, n_valid, n - n_train - n_valid,
                d, k, code, _ptr(p, dbl), _ptr(out, dbl), _ptr(curve, dbl), _ptr(info, dbl), _ptr(imp, dbl))
    return {"raw": out.T, "valid": info[0], "best_round": int(info[1]), "rounds": int(info[2]),
            "leaves": info[3], "oblique_share": info[4], "importance": imp, "curve": curve, "time": time.time() - t}
