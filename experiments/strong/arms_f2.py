"""The parts built by the lanes of 2026-12-23, one at a time and together, on top of S_full_node; splits 3 and 4."""
from arms_c1 import CAT
from arms_f1 import ARMS as F1

F = {k: v for k, _, v in F1}
BASE, LEAF = F["S_full_node"], F["L_full_node"]
CURVE = dict(glm_hinge=5, glm_bent=0.95, glm_duel=0.9)    # whole one-column curves beside the lines
LEVEL = dict(glm_cat=1)                                   # level means of categorical columns beside the lines
KEEP = dict(ob_keep=0.8)                                  # good pairs survive a tree, as in the leaf-wise arms
POOL = dict(KEEP, ob_lines=0.25, ob_z=2.0)                # with places for pairs that the lines use up
SMOOTH = dict(sm_start=5, sm_race=1, sm_metric=3, sm_edge=1.0)  # a cross-fitted kernel ridge against every tree
SLOPE = dict(slope_split=1)
ALL = dict(CURVE, **LEVEL, **POOL, **CAT, **SMOOTH)
# arms with the same smooth model stand together: it is fitted once for all of them
ARMS = [(k, "lab", v) for k, v in {
    "S_full_node": BASE,
    "S_fn_cat": dict(BASE, **CAT), "S_fn_keep": dict(BASE, **KEEP), "S_fn_pool": dict(BASE, **POOL), "S_fn_pool_cat": dict(BASE, **POOL, **CAT),
    "S_fn_curves": dict(BASE, **CURVE), "S_fn_curves_lev": dict(BASE, **CURVE, **LEVEL), "S_fn_slope": dict(BASE, **SLOPE), "S_fn_slope_draw": dict(BASE, **SLOPE, slope_draw=1),
    "S_fn_smooth_lin": dict(BASE, **{**SMOOTH, "sm_kernel": 1}),
    "S_fn_smooth": dict(BASE, **SMOOTH), "S_fn_smooth_safe": dict(BASE, **{**SMOOTH, "sm_edge": 3.0}),
    "S_fn_all": dict(BASE, **ALL), "S_fn_all_slope": dict(BASE, **ALL, **SLOPE), "L_fn_all": dict(LEAF, **CURVE, **LEVEL, **SMOOTH),
}.items()]
