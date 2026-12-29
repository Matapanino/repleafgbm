"""Wave 1: one lever at a time against the current library recipe, plus rivals.

Rival "td" settings are the published meta-tuned defaults of pytabkit
(Holzmueller et al., arXiv 2407.04491), pasted from its default_params.py.
"""

LGB_TD = {
    "@class": dict(learning_rate=0.04, bagging_fraction=0.75, bagging_freq=1, num_leaves=50, min_data_in_leaf=40, min_sum_hessian_in_leaf=1e-7),
    "@regression": dict(learning_rate=0.05, bagging_fraction=0.7, bagging_freq=1, num_leaves=100, min_data_in_leaf=3, min_sum_hessian_in_leaf=1e-7),
}
XGB_TD = {
    "@class": dict(eta=0.08, min_child_weight=5e-6, reg_lambda=0.0, max_depth=6, colsample_bylevel=0.9, subsample=0.65),
    "@regression": dict(eta=0.05, min_child_weight=2.0, reg_lambda=0.0, max_depth=9, subsample=0.7),
}
CAT_TD = {
    "@class": dict(learning_rate=0.08, l2_leaf_reg=1e-5, boosting_type="Plain", bootstrap_type="Bernoulli", subsample=0.9, max_depth=7,
                   random_strength=0.8, one_hot_max_size=15, leaf_estimation_iterations=1),
    "@regression": dict(learning_rate=0.09, l2_leaf_reg=1e-5, boosting_type="Plain", bootstrap_type="Bernoulli", subsample=0.9, max_depth=9,
                        random_strength=0.0, one_hot_max_size=20, leaf_estimation_iterations=20),
}
RIVAL_ARMS = [
    ("lgb_default", "lightgbm", {}), ("xgb_default", "xgboost", {}), ("cat_default", "catboost", {}),
    ("lgb_td", "lightgbm", LGB_TD), ("xgb_td", "xgboost", XGB_TD), ("cat_td", "catboost", CAT_TD),
]

# The shipped default: linear leaves over all numeric columns, no sampling, NaN left.
CUR = dict(leaf=1, min_linear=40)
S = dict(subsample=0.8, colsample_tree=0.8)
PATH = dict(leaf=2, min_linear=40, lin_scale=1, lin_select=1, l2_lin=0.1)
LEVERS = {
    "cur_linear": CUR,
    "cur_const": dict(leaf=0),
    # sampling and randomisation
    "const_samp": dict(leaf=0, **S),
    "const_node": dict(leaf=0, subsample=0.8, colsample_node=0.6),
    "const_extra": dict(leaf=0, extra_trees=1, **S),
    "const_sym": dict(leaf=0, symmetric=1, max_depth=6, min_data=1, colsample_node=0.8, subsample=0.8),
    "const_loo": dict(leaf=0, loo=1.0, **S),
    "const_small": dict(leaf=0, num_leaves=12, min_data=5, **S),
    # how the linear leaf is regularised and which columns it sees
    "lin_samp": dict(CUR, **S),
    "lin_gcv": dict(CUR, lin_scale=1, lin_select=1, l2_lin=0.1, **S),
    "path_plain": dict(CUR, leaf=2, **S),
    "path_gcv": dict(PATH, **S),
    "path_gain": dict(PATH, gain_linear=0.5, **S),
    # random pair columns drawn for every tree and offered to the splitter
    "ob_lin": dict(leaf=0, ob_num=-1, ob_ops=0, z_clip=5, **S),
    "ob_dp": dict(leaf=0, ob_num=-1, ob_ops=2, z_clip=5, **S),
    "ob_mix": dict(leaf=0, ob_num=-1, ob_ops=1, z_clip=5, **S),
    "ob_mix_imp": dict(leaf=0, ob_num=-1, ob_ops=1, ob_imp=1, z_clip=5, **S),
    "ob_mix_path": dict(PATH, ob_num=-1, ob_ops=1, ob_imp=1, z_clip=5, **S),
}
ARMS = RIVAL_ARMS + [(k, "lab", v) for k, v in LEVERS.items()]
