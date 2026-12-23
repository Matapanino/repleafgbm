"""Our own 20 settings, drawn as CatBoost's are in ``arms_rivals_tuned``: 20 against 20 on split 3 (the cells of f2 and g1).

Three fixed shapes first, then 17 random draws, all on the recipe that i1 left standing: lines plus level sets, no
smooth model. What is searched is what every GBDT user searches: shape, depth, rate, regularisation, sampling.
"""
import numpy as np
from arms_f1 import ARMS as F1
from arms_f2 import ARMS as F2, CAT
from arms_rivals_tuned import LR, N_TRIALS, draw

RECIPE = {k: v for k, _, v in F2}["S_fn_cat"]
FEW = dict(cat_min_group=CAT["cat_min_group"])  # the leaf-wise arms asked for 100 rows per category so far
LEAFWISE = dict({k: v for k, _, v in F1}["L_full_node"], **FEW)
PLAIN = {k: v for k, v in LEAFWISE.items() if k not in ("leaf", "min_linear", "lin_scale", "lin_select", "l2_lin")}  # constant leaves
DEEP = dict(PLAIN, max_depth=6, num_leaves=64)  # the depth-wise shape: every node its own split, to a fixed depth

COMMON = dict(lr=LR, l2=("log", 0.01, 5.0), subsample=("uni", 0.6, 0.9), colsample_tree=("uni", 0.6, 1.0), ob_keep=[0.0, 0.8], ob_num=[-1, -1, 0], cat_min_group=[1, 10, 30])
SHAPES = {"S": dict(max_depth=("int", 4, 8), min_data=("logint", 1, 20)),
          "D": dict(max_depth=("int", 4, 8), min_data=("logint", 1, 40), linear=[False, True]),
          "L": dict(num_leaves=("logint", 8, 128), min_data=("logint", 5, 60), linear=[False, True])}


def trial(rng):
    shape = "SDL"[int(rng.integers(3))]
    p = draw(dict(SHAPES[shape], **COMMON), rng)
    if shape == "S":
        return {**RECIPE, **p}
    base = LEAFWISE if p.pop("linear") else PLAIN
    if shape == "D":
        p["num_leaves"] = 2 ** p["max_depth"]
    return {**base, **p}


def settings(seed=4):
    rng = np.random.default_rng(seed)
    return [RECIPE, LEAFWISE, DEEP] + [trial(rng) for _ in range(N_TRIALS - 3)]


ARMS = [(f"ours#{i}", "lab", p) for i, p in enumerate(settings())]
ARMS += [("L_old", "lab", {k: v for k, _, v in F1}["L_full_node"])]  # the leaf-wise arm with 100 rows per category, against ours#1
ARMS += [a for a in F1 if a[0] in ("cat_default", "cat_td")]  # CatBoost's trials 0 and 1, which g1 leaves to f1
