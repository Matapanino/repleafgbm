"""Wave 1: one lever at a time against the current library recipe, plus three rivals."""

# The shipped default: linear leaves over all numeric columns, no sampling, NaN left.
CUR = dict(leaf=1, min_linear=40)
# Rival defaults at the shared learning rate; tuned defaults follow once their sources are checked.
RIVAL_ARMS = [("lgb_default", "lightgbm", {}), ("xgb_default", "xgboost", {}), ("cat_default", "catboost", {})]

S = dict(subsample=0.8, colsample_tree=0.8)
LEVERS = {
    "cur_linear": CUR,
    "cur_const": dict(leaf=0),
    # sampling and capacity
    "const_samp": dict(leaf=0, **S),
    "const_node": dict(leaf=0, subsample=0.8, colsample_node=0.6),
    "const_noise": dict(leaf=0, random_strength=1.0, rs_decay=1.0, **S),
    "const_boot": dict(leaf=0, bag_temp=1.0, colsample_node=0.6),
    "const_smooth": dict(leaf=0, path_smooth=10, **S),
    "const_loo": dict(leaf=0, loo=1.0, **S),
    "const_sym": dict(leaf=0, symmetric=1, max_depth=6, min_data=1, colsample_node=0.8, subsample=0.8),
    # how the linear leaf is regularised and which columns it sees
    "lin_samp": dict(CUR, **S),
    "lin_path": dict(CUR, leaf=2, **S),
    "lin_gcv": dict(CUR, lin_scale=1, lin_select=1, l2_lin=0.1, **S),
    "path_gcv": dict(CUR, leaf=2, lin_scale=1, lin_select=1, l2_lin=0.1, **S),
    "path_gain": dict(CUR, leaf=2, lin_scale=1, lin_select=1, l2_lin=0.1, gain_linear=1, **S),
    "lin_trend": dict(CUR, lin_scale=1, lin_select=1, l2_lin=0.1, trend=1.0, **S),
    # sparse projections
    "ob_const": dict(leaf=0, ob_num=-1, z_clip=5, **S),
    "ob_ls": dict(leaf=0, ob_num=-1, ob_weights=2, z_clip=5, **S),
    "ob_path": dict(CUR, leaf=2, lin_scale=1, lin_select=1, l2_lin=0.1, ob_num=-1, z_clip=5, **S),
    "nan_learn": dict(leaf=0, nan_learn=1, **S),
}
ARMS = RIVAL_ARMS + [(k, "lab", v) for k, v in LEVERS.items()]
