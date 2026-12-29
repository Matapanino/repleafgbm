"""Confirmation on new splits: seeds 3 and 4 were not used for any choice so far.

What passed c2 (a lower rate) and e1 (lines outside, trees for the rest) meets fresh data, next to
CatBoost with the same number of settings. Cells are deterministic, so f2 can reuse the bases here.
"""
import arms_e1
from arms_c1 import L, S
from arms_wave1 import CAT_TD, LGB_TD, XGB_TD

SLOW = dict(lr=0.025)
E1 = {k: v for k, _, v in arms_e1.ARMS}
LINES = {k: E1[k] for k in ("S_full_node", "L_full_node", "S_line_pairs", "L_line")}
CATS = {"cat_default": {}, "cat_td": CAT_TD, "cat_default_lr025": dict(learning_rate=0.025),
        "cat_td_lr025": {task: dict(p, learning_rate=0.025) for task, p in CAT_TD.items()}}  # the per-task values win over top-level ones
ARMS = [(k, "lab", v) for k, v in {"S": S, "L": L, **LINES}.items()]
ARMS += [(f"{k}_lr025", "lab", dict(v, **SLOW)) for k, v in {"S": S, "L": L, "S_full_node": LINES["S_full_node"], "L_full_node": LINES["L_full_node"]}.items()]
ARMS += [(k, "catboost", v) for k, v in CATS.items()] + [("lgb_td", "lightgbm", LGB_TD), ("xgb_td", "xgboost", XGB_TD)]
