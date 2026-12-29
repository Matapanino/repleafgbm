"""What five independent reviews of the trainer proposed (2026-12-24), one switch at a time on the recipe ``S_fn_cat``.

``@only`` names the tables on which a switch can change anything; elsewhere the first arm's numbers are copied.
"""
from arms_f2 import ARMS as F2

BASE = {k: v for k, _, v in F2}["S_fn_cat"]
# Corrections: the old behaviour was an error or a hole. They stay unless they do harm.
FIXES = {"exact": dict(glm_exact=1), "exact2": dict(glm_exact=2), "mc": dict(mc_step=1), "nan": dict(nan_learn=1), "sets2": dict(sym_cat=2), "edges": dict(ob_edges=1), "many": dict(cat_many=1)}
# Ideas: they must win.
IDEAS = {"charge": dict(gain_charge=1.0), "sets2_charge": dict(sym_cat=2, gain_charge=1.0), "price": dict(glm_price=1.0), "imp": dict(glm_imp=1), "noise": dict(score_noise=1.0), "flat": dict(flat_hess=1),
         "clip": dict(leaf_clip=4.0), "two": dict(cat_two=1), "d8": dict(max_depth=8), "slow": dict(lr=0.025, patience=200, rounds=6000)}
ONLY = {"exact": "class", "exact2": "class", "mc": "multiclass", "nan": "missing", "sets2": "cat", "many": "many", "sets2_charge": "cat", "flat": "class", "clip": "class", "two": "two"}
ALL = dict(glm_exact=2, mc_step=1, nan_learn=1, sym_cat=2, ob_edges=1, cat_many=1)

ARMS = [("K_base", "lab", BASE)]
ARMS += [(f"K_{k}", "lab", {**BASE, **v, **({"@only": ONLY[k]} if k in ONLY else {})}) for k, v in {**FIXES, **IDEAS}.items()]
ARMS += [("K_fixes", "lab", {**BASE, **ALL}), ("K_fixes_charge", "lab", {**BASE, **ALL, "gain_charge": 1.0})]
