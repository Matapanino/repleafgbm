"""svw: rivals with wider grids. In svf the largest AFT scale and forest leaf were chosen most often."""
AFT = dict(family="xgboost",
           among=[dict(objective="survival:aft", max_depth=d, min_child_weight=5,
                       aft_loss_distribution=law, aft_loss_distribution_scale=s)
                  for d in (1, 2, 3) for law in ("normal", "logistic") for s in (1, 2, 4)])
XGB = dict(family="xgboost",
           among=[dict(objective="survival:cox", max_depth=d, min_child_weight=w)
                  for d in (1, 2, 3) for w in (0.1, 1, 5, 20)])
FOREST = dict(family="sksurv",
              among=[dict(kind="forest", min_samples_leaf=m) for m in (50, 100, 200)])
ARMS = [
    ("lib_folds", "library", dict(n_folds=4)),  # must repeat svf exactly
    ("aft_wide", "pick", AFT),
    ("xgb_wide", "pick", XGB),
    ("forest_wide", "pick", FOREST),
    ("aft_folds", "aft_folds", AFT),
]
