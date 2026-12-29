"""Does every model run, and do its scores make sense, on one small made-up table? Not evidence about quality."""
import sys
import time

import numpy as np
from models import run

ARMS = dict(
    ridge=("ridge", {}), cox=("repleaf", dict(loss="cox")), mm_log=("repleaf", dict(loss="coxmm", log_leaf=True)),
    mm_log_events=("repleaf", dict(loss="coxmm", log_leaf=True, min_events=5)), power=("repleaf", dict(loss="coxmm", log_leaf=True, power=0.5)),
    aft=("repleaf", dict(loss="aft", noise="normal")), aft_extreme=("repleaf", dict(loss="aft", noise="extreme")),
    lines=("repleaf", dict(loss="coxmm", log_leaf=True, linear_steps=20)), two=("two_heads", dict(s=0.5, log_leaf=True)), cure=("two_heads", dict(loss="cure")),
    frailty=("repleaf", dict(loss="frailty", log_leaf=True)), start_frailty=("repleaf", dict(loss="frailty", log_leaf=True, start="crossfit")),
    start_cv=("repleaf", dict(loss="coxmm", log_leaf=True, start="crossfit")), start_cv_seen=("repleaf", dict(loss="coxmm", log_leaf=True, start="crossfit", see_start=True)),
    odds=("repleaf", dict(loss="frailty", log_leaf=True, theta=1.0)), hazard=("hazard", {}), hazard_start=("hazard", dict(start="ridge")),
    own_shape=("two_heads", dict(loss="law", clock="log", log_leaf=True)), own_ageing=("two_heads", dict(loss="law", clock="time", log_leaf=True)),
    start_two=("two_heads", dict(s=0.5, log_leaf=True, start=True)), hitting=("two_heads", dict(loss="hitting")), timed=("timed", dict(start=False)), start_timed=("timed", {}),
    pull=("repleaf", dict(loss="coxmm", log_leaf=True, pull=100)), start_pull=("repleaf", dict(loss="coxmm", log_leaf=True, pull=100, start="crossfit")),
    start_slope=("repleaf", dict(loss="coxmm", start="crossfit", see_start=True, leaf_model="embedded_linear", encoder="identity", slope=10.0)),
    xgb_cox=("xgboost", dict(objective="survival:cox")), xgb_aft=("pick", dict(family="xgboost", among=[dict(objective="survival:aft", min_child_weight=5, aft_loss_distribution="normal", aft_loss_distribution_scale=v) for v in (0.3, 0.5, 1.0, 2.0)])),
    cat=("catboost", {}), sk_gb=("sksurv", dict(kind="boosting")), sk_rsf=("pick", dict(family="sksurv", among=[dict(kind="forest", min_samples_leaf=v) for v in (5, 15, 50)])))


def table(seed, n):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 6))
    X[:, 4] = r.integers(0, 4, n)
    X[r.random((n, 6)) < 0.05] = np.nan
    Z = np.nan_to_num(X)
    f = 0.8 * Z[:, 0] + np.where(Z[:, 1] > 0, 0.7, -0.7) * (Z[:, 2] > 0) + 0.5 * (Z[:, 4] == 2)
    t = r.weibull(1.4, n) * np.exp(-f / 1.4) * 10
    c = r.exponential(15, n)
    return X, [0, 0, 0, 0, 1, 0], np.where(t <= c, np.maximum(t, 1e-3), -np.maximum(c, 1e-3))


if __name__ == "__main__":
    n = 900
    X, cat, y = table(0, n)
    for name in sys.argv[1:] or ARMS:
        start = time.time()
        try:
            out = run(*ARMS[name], X, cat, y, 480, 160, 1)
            print(f"{name:14s} {time.time() - start:5.1f}s", {k: round(float(v), 4) for k, v in out.items()}, flush=True)
        except Exception as e:  # noqa: BLE001 - show every broken arm at once
            print(f"{name:14s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
