"""svf: the frozen comparison. Each rotated fit picks on its own held-out part."""
from arms_sv1 import ARMS as SV1

DEPTHS = (2, 3, 4, 6)
CAT = dict(family="catboost", maximize=True,
           among=[dict(depth=d, l2_leaf_reg=reg) for d in DEPTHS for reg in (3, 30)])
XGB = dict(family="xgboost",
           among=[dict(objective="survival:cox", max_depth=d, min_child_weight=w)
                  for d in DEPTHS for w in (0.1, 1)])
AFT = dict(family="xgboost",
           among=[dict(objective="survival:aft", max_depth=d, min_child_weight=5,
                       aft_loss_distribution="normal", aft_loss_distribution_scale=s)
                  for d in (2, 3) for s in (0.3, 0.5, 1, 2)])
ARMS = [
    ("lib_folds", "library", dict(n_folds=4)),
    ("lib_time", "library", dict(n_folds=4, time_varying=True)),
    ("lib_one", "library", {}),
    ("cat_tuned", "pick", CAT),
    ("xgb_tuned", "pick", XGB),
    ("aft_tuned", "pick", AFT),
    *(a for a in SV1 if a[0] in ("sk_boost", "sk_forest")),
    ("cat_folds", "rotate", dict(member=["pick", CAT])),
    ("xgb_folds", "rotate", dict(member=["pick", XGB])),
    ("ridge_all", "ridge", dict(all=True)),
]
