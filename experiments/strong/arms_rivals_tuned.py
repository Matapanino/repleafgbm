"""Equal-budget random search for the rivals. Trial 0 is the library default, trial 1 the published tuned default.

Spaces follow TabArena (arXiv 2506.16791, tables C.1-C.3). The one change is the
learning-rate floor (0.02 instead of 0.005) because rounds are capped at 3000
here; it applies to every family, ours included. ``analyze.py`` collapses the
trials ``name#k`` to the one with the lowest validation loss.
"""
import numpy as np
from arms_wave1 import CAT_TD, LGB_TD, XGB_TD

N_TRIALS = 20


def draw(space, rng):
    out = {}
    for k, v in space.items():
        if isinstance(v, list):
            out[k] = v[int(rng.integers(len(v)))]
        elif isinstance(v, tuple):
            kind, lo, hi = v
            if kind == "uni":
                out[k] = float(rng.uniform(lo, hi))
            elif kind == "log":
                out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            elif kind == "int":
                out[k] = int(rng.integers(lo, hi + 1))
            else:  # logint
                out[k] = int(np.clip(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))), lo, hi))
        else:
            out[k] = v
    return out


LR = ("log", 0.02, 0.1)
LIGHTGBM = dict(learning_rate=LR, feature_fraction=("uni", 0.4, 1.0), bagging_fraction=("uni", 0.7, 1.0), bagging_freq=1,
                num_leaves=("logint", 2, 200), min_data_in_leaf=("logint", 1, 64), extra_trees=[False, True],
                min_data_per_group=("logint", 2, 100), cat_l2=("log", 5e-3, 2.0), cat_smooth=("log", 1e-3, 100.0),
                max_cat_to_onehot=("logint", 8, 100), lambda_l1=("uni", 1e-4, 1.0), lambda_l2=("uni", 1e-4, 2.0))
XGBOOST = dict(eta=LR, max_depth=("logint", 4, 10), min_child_weight=("log", 1e-3, 5.0), subsample=("uni", 0.6, 1.0),
               colsample_bylevel=("uni", 0.6, 1.0), colsample_bynode=("uni", 0.6, 1.0), reg_alpha=("uni", 1e-4, 5.0),
               reg_lambda=("uni", 1e-4, 5.0), grow_policy=["depthwise", "lossguide"], max_cat_to_onehot=("logint", 8, 100),
               max_leaves=("logint", 8, 1024))
CATBOOST = dict(learning_rate=LR, bootstrap_type="Bernoulli", subsample=("uni", 0.7, 1.0), grow_policy=["SymmetricTree", "Depthwise"],
                depth=("int", 4, 8), colsample_bylevel=("uni", 0.85, 1.0), l2_leaf_reg=("log", 1e-4, 5.0),
                leaf_estimation_iterations=("logint", 1, 20), one_hot_max_size=("logint", 8, 100), model_size_reg=("log", 0.1, 1.5),
                max_ctr_complexity=("int", 2, 5), boosting_type="Plain")


def trials(name, family, first, space, seed):
    rng = np.random.default_rng(seed)
    cfgs = list(first) + [draw(space, rng) for _ in range(N_TRIALS - len(first))]
    return [(f"{name}#{i}", family, c) for i, c in enumerate(cfgs)]


ARMS = (trials("lgb_tuned", "lightgbm", [{}, LGB_TD], LIGHTGBM, 1) + trials("xgb_tuned", "xgboost", [{}, XGB_TD], XGBOOST, 2)
        + trials("cat_tuned", "catboost", [{}, CAT_TD], CATBOOST, 3))
