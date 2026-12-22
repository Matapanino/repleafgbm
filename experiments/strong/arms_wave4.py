"""Wave 4: linear leaves as the main ingredient (size, representation, warm start), with and without pair columns."""

S = dict(subsample=0.8, colsample_tree=0.8)
PATH = dict(leaf=2, min_linear=40, lin_scale=1, lin_select=1, l2_lin=0.1, **S)
FULL = dict(PATH, leaf=1)
PAIR = dict(ob_num=-1, ob_ops=1, ob_imp=1, ob_keep=0.8, z_clip=5)
CONST = dict(leaf=0, **S)
VARIANTS = {
    # representation of the leaf inputs
    "path_rank": dict(PATH, z_rank=1), "path_clip": dict(PATH, z_clip=3), "full_rank": dict(FULL, z_rank=1),
    # small trees with rich leaves
    "path_l8": dict(PATH, num_leaves=8), "path_l16": dict(PATH, num_leaves=16), "full_l8": dict(FULL, num_leaves=8),
    # stronger ridge, partial use of the slopes, demand for a clear win over the constant
    "path_half": dict(PATH, lin_shrink=0.5), "path_margin": dict(PATH, lin_margin=0.05), "path_n10": dict(PATH, lin_rows_per_coef=10),
    "path_top3": dict(PATH, lin_max_feats=3), "path_gain1": dict(PATH, gain_linear=1.0, gain_l2=5.0),
    # root-linear warm start
    "warm_const": dict(CONST, warm_linear=2), "warm_const_rank": dict(CONST, warm_linear=2, z_rank=1), "warm_path": dict(PATH, warm_linear=2),
    # pair columns on top
    "pair_const": dict(CONST, **PAIR), "pair_path_l16": dict(PATH, num_leaves=16, **PAIR), "pair_warm": dict(CONST, warm_linear=2, **PAIR),
    "pair_extra": dict(CONST, extra_trees=1, **PAIR), "pair_path_half": dict(PATH, lin_shrink=0.5, **PAIR),
    "pair_l64_min5": dict(CONST, num_leaves=64, min_data=5, **PAIR), "pair_l12_min5": dict(CONST, num_leaves=12, min_data=5, **PAIR),
    "pair_bag4": dict(CONST, n_bags=4, **PAIR), "const_bag4": dict(CONST, n_bags=4),
}
ARMS = [(k, "lab", v) for k, v in VARIANTS.items()]
