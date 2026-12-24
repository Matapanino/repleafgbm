"""Acceptance run of the library itself on the second table set, before its two opt-in features go to main.

Same settings as `arms_b1.py`; CatBoost is not fitted again, i1 and i2 hold its 20 trials on the same cells.
"""
from arms_b1 import SHAPES

ARMS = [("rl_shipped", "repleaf", {}), ("rl_const", "repleaf", SHAPES["const"]), ("rl_const_pairs", "repleaf", dict(SHAPES["const"], split_pairs=1.0)),
        ("rl_sym", "repleaf", dict(SHAPES["obl"], grow_policy="symmetric")), ("rl_obl", "repleaf", SHAPES["obl"]), ("rl_obl_pairs", "repleaf", dict(SHAPES["obl"], split_pairs=1.0))]
