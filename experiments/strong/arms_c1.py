"""Third screen: new mechanisms, one at a time, on the two shapes that lead so far.

``S`` is the research twin of the library's oblivious trees with pair columns, the first arm
whose interval against CatBoost lay below 0. ``L`` is the leaf-wise pair tree with path-linear leaves.
Seeds 1 and 2.
"""
from arms_wave1 import LEVERS, RIVAL_ARMS

SAMP = dict(subsample=0.8, colsample_tree=0.8)
PATH = dict(leaf=2, min_linear=40, lin_scale=1, lin_select=1, l2_lin=0.1)
PAIR = dict(ob_num=-1, ob_ops=1, ob_imp=1, z_clip=5)
S = dict(leaf=0, symmetric=1, max_depth=6, min_data=1, subsample=0.8, **PAIR)
L = dict(PATH, ob_keep=0.8, **PAIR, **SAMP)
SMALL = dict(PATH, num_leaves=8, **SAMP)
EXACT = {k: dict(thr_place=v, thr_exact=1) for k, v in {"mid": 1, "rand": 2, "left": 3}.items()}
CAT = dict(sym_cat=1, cat_min_group=10)
DEEP = dict(num_leaves=128, min_data=3)
# a linear fit that is bounded, that trees can undo, and whose step is chosen on rows outside the sample
BACK = dict(warm_linear=1, lin_binned=1, lin_step=1)
EVERY = dict(lin_every=5, lin_binned=1, lin_step=1)
# grow in full, then cut the branches that do not lower the loss on the rows outside the sample
PRUNE = dict(honest=1.0, honest_prune=1)

SYM_ARMS = {
    "sym": LEVERS["const_sym"], "S": S,
    # which pairs, which columns, which rows
    "S_node8": dict(S, colsample_node=0.8), "S_keep": dict(S, ob_keep=0.8), "S_n2": dict(S, ob_num=-2), "S_nosub": dict(S, subsample=1.0),
    # where the cut goes; "left" is the control that only leaves the bin grid
    **{f"S_{k}": dict(S, **v) for k, v in EXACT.items()}, "S_gap": dict(S, thr_place=2),
    # leaf values from rows that did not choose the structure
    "S_oob1": dict(S, leaf_oob=1.0), "S_oob3": dict(S, leaf_oob=3.0), "S_half2": dict(S, subsample=0.5, leaf_oob=2.0),
    # category subsets; nodes that may leave the shared split at a price (0 = always when better)
    "S_cat": dict(S, **CAT), "S_own0": dict(S, dev_price=0.0), "S_own1": dict(S, dev_price=1.0), "S_own2": dict(S, dev_price=2.0),
    "S_charge": dict(S, gain_charge=1.0), "S_path": dict(S, **PATH), "S_nan": dict(S, ob_nan=1),
    "S_back": dict(S, **BACK), "S_every": dict(S, **EVERY),
    "S_prune": dict(S, **PRUNE), "S_d8": dict(S, max_depth=8), "S_d8_prune": dict(S, max_depth=8, **PRUNE),
    "S_all": dict(S, **CAT, **EXACT["rand"], leaf_oob=1.0, dev_price=2.0),
    "S_all_path": dict(S, **{**PATH, **CAT, **EXACT["rand"]}, leaf_oob=1.0, dev_price=2.0),
}
LEAF_ARMS = {
    "L": L, "L_fresh": dict(L, ob_keep=0.0), "L_mid": dict(L, **EXACT["mid"]), "L_rand": dict(L, **EXACT["rand"]), "L_oob1": dict(L, leaf_oob=1.0),
    "L_allcols": dict(L, colsample_tree=1.0),
    # deep trees that must justify every split, against deep trees that need not
    "L_deep": dict(L, **DEEP), "L_evid05": dict(L, **DEEP, min_evidence=0.5), "L_evid1": dict(L, **DEEP, min_evidence=1.0),
    "L_prune": dict(L, **PRUNE), "L_deep_prune": dict(L, **DEEP, **PRUNE),
    "L_back": dict(L, **BACK), "L_every": dict(L, **EVERY), "L_nan": dict(L, ob_nan=1),
    "small": SMALL, "small_rand": dict(SMALL, **EXACT["rand"]),
}
MIX_ARMS = {"mix_even": dict(L, mix=1), "mix_credit": dict(L, mix=2), "S_bag3": dict(S, n_bags=3)}
RIVALS = [a for a in RIVAL_ARMS if a[0] in ("cat_default", "cat_td", "lgb_td")]
OURS = [("lab", S), ("lab", L), ("lab", SMALL)]
CATS = [a[1:] for a in RIVALS if a[1] == "catboost"]
TEAMS = [(f"team_{h}", "team", dict(members=OURS, how=h)) for h in ("race", "mean", "weights")]
TEAMS += [(f"cats_{h}", "team", dict(members=CATS, how=h)) for h in ("race", "mean")]
ARMS = RIVALS + [(k, "lab", v) for k, v in {**SYM_ARMS, **LEAF_ARMS, **MIX_ARMS}.items()] + TEAMS
