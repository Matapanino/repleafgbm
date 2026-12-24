"""Is the library's guard on rare categories too strict? q1: development tables with categories; q2: those of the second set."""
from arms_b1 import SHAPES
from arms_wave1 import LGB_TD

CONST, G10, LGB = SHAPES["const"], dict(min_data_per_group=10), dict(lgb_rule=True)
ARMS = [("rl_shipped", "repleaf", {}), ("rl_shipped_g10", "repleaf", G10), ("rl_shipped_lgb", "repleaf", LGB),
        ("rl_const", "repleaf", CONST), ("rl_const_g10", "repleaf", {**CONST, **G10}), ("rl_const_lgb", "repleaf", {**CONST, **LGB}), ("lgb_td", "lightgbm", LGB_TD)]
