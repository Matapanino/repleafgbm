"""Library check on seeds 1 and 2, which the first screen never used.

Two questions about the library's own code: do pair columns help each of three
tree/leaf shapes, everything else equal, and does letting nodes skip a level
("oblivious") improve on the current "symmetric" rule?
"""
from arms_wave1 import RIVAL_ARMS

ROW = dict(subsample=0.8, subsample_freq=1)
SHAPES = {
    "const": dict(leaf_model="constant", colsample_bytree=0.8, **ROW),
    "linear": dict(leaf_model="embedded_linear", colsample_bytree=0.8, **ROW),
    "obl": dict(leaf_model="constant", grow_policy="oblivious", max_depth=6, num_leaves=64, min_samples_leaf=1, **ROW),
}
ARMS = [a for a in RIVAL_ARMS if a[0] in ("cat_default", "cat_td", "lgb_td")] + [("rl_shipped", "repleaf", {})]
for _name, _p in SHAPES.items():
    ARMS += [(f"rl_{_name}", "repleaf", _p), (f"rl_{_name}_pairs", "repleaf", dict(_p, split_pairs=1.0))]
ARMS += [("rl_sym", "repleaf", dict(SHAPES["obl"], grow_policy="symmetric"))]
# Dropping whole columns per tree is the suspect behind the one table that got much worse.
ARMS += [("rl_const_pairs_allcols", "repleaf", dict(SHAPES["const"], colsample_bytree=1.0, split_pairs=1.0))]
