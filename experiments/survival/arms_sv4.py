"""Fourth comparison: do the mean of the fold models and the second score add up? (name, family, parameters)"""
from arms_sv3 import OTHER, START, TWO

ARMS = [
    ("start", "repleaf", START),
    ("start_rotate", "rotate", dict(member=["repleaf", START])),
    ("rotate_placebo", "rotate", dict(member=["repleaf", OTHER], split=1000)),
    ("rotate_eight", "rotate", dict(member=["repleaf", START], folds=8)),
    ("cv_two_heads", "refit", dict(member=["two_heads", TWO])),
    ("rotate_two_heads", "rotate", dict(member=["two_heads", TWO])),
    ("ridge_all", "ridge", dict(all=True)),
]
