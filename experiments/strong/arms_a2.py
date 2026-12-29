"""Second screen: one-factor changes around pair columns + path-linear leaves.

Runs on seeds 1 and 2, which the first screen never touched, so the arms repeated
from it are an honest replication rather than a winner re-read on its own data.
"""
from arms_wave1 import LEVERS, RIVAL_ARMS

SAMP = dict(subsample=0.8, colsample_tree=0.8)
SYM = dict(symmetric=1, max_depth=6, min_data=1, subsample=0.8, colsample_node=0.8)
PATH = dict(leaf=2, min_linear=40, lin_scale=1, lin_select=1, l2_lin=0.1)
PAIR = dict(ob_num=-1, ob_ops=1, ob_imp=1, ob_keep=0.8, z_clip=5)
P = dict(**PATH, **PAIR, **SAMP)

REPEATS = {k: LEVERS[k] for k in ("cur_linear", "const_sym", "ob_mix_path")}
REPEATS |= {"path_l8": dict(PATH, num_leaves=8, **SAMP), "keep8": dict(leaf=0, **PAIR, **SAMP), "keep8_path": P}
NEW = {
    # symmetric trees were the best constant-leaf shape: do they combine?
    "sym_path": dict(PATH, **SYM), "sym_pair": dict(leaf=0, **PAIR, **SYM), "sym_pair_path": dict(PATH, **PAIR, **SYM),
    "sym_pair_n2": dict(PATH, **{**PAIR, "ob_num": -2}, **SYM), "sym_nosub": dict(leaf=0, **{**SYM, "subsample": 1.0}),
    # row and column sampling hurt on noise-free targets
    "p_nosamp": dict(P, subsample=1.0, colsample_tree=1.0), "p_norow": dict(P, subsample=1.0), "p_node5": dict(P, colsample_tree=1.0, colsample_node=0.5),
    # tree size
    "p_l8": dict(P, num_leaves=8), "p_l16": dict(P, num_leaves=16), "p_l64": dict(P, num_leaves=64), "p_min5": dict(P, min_data=5),
    # how many pairs, which kinds
    "p_n2": dict(P, ob_num=-2), "p_n4": dict(P, ob_num=-4), "p_keep5": dict(P, ob_keep=0.5), "p_dp": dict(P, ob_ops=2),
    "p_group": dict(P, ob_group=0.3), "p_cats": dict(P, ob_cats=4),
    # the linear leaf
    "p_full": dict(P, leaf=1), "p_rank": dict(P, z_rank=1), "p_half": dict(P, lin_shrink=0.5), "p_margin": dict(P, lin_margin=0.05),
    # regularisation and averaging
    "p_smooth": dict(P, path_smooth=10), "p_loo": dict(P, loo=1.0), "p_extra": dict(P, extra_trees=1), "p_bag4": dict(P, n_bags=4),
}
ARMS = [a for a in RIVAL_ARMS if a[0] in ("cat_default", "cat_td", "lgb_td")] + [(k, "lab", v) for k, v in {**REPEATS, **NEW}.items()]
