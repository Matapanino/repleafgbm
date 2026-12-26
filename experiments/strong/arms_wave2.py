"""Wave 2: one-factor sensitivity around "constant leaves + random pair columns".

The base is wave 1's ``ob_mix_imp``; cells are deterministic, so both waves can
be analysed together. Rivals are not repeated.
"""

BASE = dict(leaf=0, ob_num=-1, ob_ops=1, ob_imp=1, z_clip=5, subsample=0.8, colsample_tree=0.8)
FACTORS = {
    "n05": dict(ob_num=-0.5), "n2": dict(ob_num=-2), "n4": dict(ob_num=-4),
    "ref5": dict(ob_refresh=5), "ref20": dict(ob_refresh=20), "nnz4": dict(ob_nnz=4),
    "pen2": dict(ob_penalty=2.0),
    "leaves12": dict(num_leaves=12), "leaves64": dict(num_leaves=64),
    "min5": dict(min_data=5), "min60": dict(min_data=60),
    "l2_01": dict(l2=0.1), "l2_10": dict(l2=10.0),
    "extra": dict(extra_trees=1), "node5": dict(colsample_node=0.5),
    "nosamp": dict(subsample=1.0, colsample_tree=1.0), "samp6": dict(subsample=0.6, colsample_tree=0.6),
    "group": dict(ob_group=0.3), "cats": dict(ob_cats=4),
    "sym": dict(symmetric=1, max_depth=6, min_data=1),
    "noise": dict(random_strength=1.0, rs_decay=1.0), "smooth": dict(path_smooth=10),
    "loo": dict(loo=1.0), "lr02": dict(lr=0.02), "bag4": dict(n_bags=4),
}
ARMS = [(f"mix_{k}", "lab", {**BASE, **v}) for k, v in FACTORS.items()]
