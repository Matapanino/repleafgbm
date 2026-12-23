"""Confirmation on new splits: seeds 3 and 4 were not used for any choice so far.

What earlier screens suggested (a lower rate, bending as an option per table) meets fresh data,
next to CatBoost with the same number of choices. Arms that pass e1 or e2 are added on the same
seeds later; cells are deterministic, so the bases here can be reused.
"""
from arms_c1 import L, S
from arms_d1 import AUTO, C, FLAT
from arms_wave1 import CAT_TD, LGB_TD, XGB_TD

SLOW = dict(lr=0.025)
CATS = {"cat_default": {}, "cat_td": CAT_TD, "cat_default_lr025": dict(learning_rate=0.025), "cat_td_lr025": {task: dict(p, learning_rate=0.025) for task, p in CAT_TD.items()}}  # the per-task values win over top-level ones
ARMS = [(k, "lab", v) for k, v in {
    "S": S, "L": L, "S_lr025": dict(S, **SLOW), "L_lr025": dict(L, **SLOW), "D4": FLAT, "C": C, "S_auto": dict(S, **AUTO), "C_auto": dict(C, **AUTO)}.items()]
ARMS += [(k, "catboost", v) for k, v in CATS.items()] + [("lgb_td", "lightgbm", LGB_TD), ("xgb_td", "xgboost", XGB_TD)]
