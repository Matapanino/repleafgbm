"""What passed so far meets tables that no choice has seen (dev2.json), once and unchanged; splits 3 and 4.

``arms_i2`` adds the other 18 CatBoost trials on the same cells.
"""
from arms_f1 import ARMS as F1
from arms_f2 import ARMS as F2, CAT

F = {k: v for k, _, v in F1}
G = {k: v for k, _, v in F2}
KEEP = ("S_full_node", "S_fn_cat", "S_fn_smooth_lin", "S_fn_smooth", "S_fn_smooth_safe", "S_fn_smooth_pick")
ARMS = [("S", "lab", F["S"]), ("L_full_node", "lab", F["L_full_node"])] + [(k, "lab", G[k]) for k in KEEP]
ARMS += [("S_safe_cat", "lab", dict(G["S_fn_smooth_safe"], **CAT)), ("S_safe_lr025", "lab", dict(G["S_fn_smooth_safe"], lr=0.025))]
ARMS += [a for a in F1 if a[0] in ("cat_default", "cat_td", "lgb_td", "xgb_td")]
