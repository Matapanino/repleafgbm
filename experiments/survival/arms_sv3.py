"""Third comparison: does one model on every row, with rounds learned by cross-fitting, replace four models? (name, family, parameters)"""
START = dict(loss="coxmm", log_leaf=True, start="crossfit")
OTHER = dict(START, shift=1000)
TWO = dict(s=0.5, log_leaf=True, one_head=True, start=True)
ARMS = [
    ("start", "repleaf", START),
    ("start_placebo", "repleaf", OTHER),
    ("start_rotate", "rotate", dict(member=["repleaf", START])),
    ("refit", "refit", dict(member=["repleaf", START], folds=1, rule="mean")),
    ("cv_refit", "refit", dict(member=["repleaf", START])),
    ("cv_refit_mean", "refit", dict(member=["repleaf", START], rule="mean")),
    ("cv_refit_placebo", "refit", dict(member=["repleaf", OTHER], split=1000)),
    ("cv_refit_four", "refit", dict(member=["repleaf", START], copies=4)),
    ("cv_leaves4", "refit", dict(member=["repleaf", dict(START, num_leaves=4)])),
    ("start_two_heads", "two_heads", TWO),
    ("cv_two_heads", "refit", dict(member=["two_heads", TWO])),
    ("ridge", "ridge", {}),
    ("ridge_rotate", "rotate", dict(member=["ridge", {}])),
    ("ridge_all", "ridge", dict(all=True)),
]
