"""Wave 3: evolving pair pools and fixed pair columns, on constant and linear leaves."""

BASE = dict(leaf=0, ob_num=-1, ob_ops=1, ob_imp=1, z_clip=5, subsample=0.8, colsample_tree=0.8)
PATH = dict(leaf=2, min_linear=40, lin_scale=1, lin_select=1, l2_lin=0.1)
PLAIN = dict(leaf=0, subsample=0.8, colsample_tree=0.8)
VARIANTS = {
    "keep5": dict(BASE, ob_keep=0.5), "keep8": dict(BASE, ob_keep=0.8), "keep8_ref5": dict(BASE, ob_keep=0.8, ob_refresh=5),
    "keep5_n2": dict(BASE, ob_keep=0.5, ob_num=-2), "keep8_n2": dict(BASE, ob_keep=0.8, ob_num=-2),
    "keep8_n4": dict(BASE, ob_keep=0.8, ob_num=-4), "keep8_dp": dict(BASE, ob_keep=0.8, ob_ops=2),
    "keep8_lin": dict(BASE, ob_keep=0.8, ob_ops=0), "keep8_path": dict(BASE, **{**PATH, "ob_keep": 0.8}),
    "keep8_group": dict(BASE, ob_keep=0.8, ob_group=0.3), "keep8_nz": dict(BASE, ob_keep=0.8, ob_decay=0.9),
    "stat6_dp": dict(PLAIN, static_top=6), "stat6_dpr": dict(PLAIN, static_top=6, static_ops="dpr"),
    "stat10_dpr": dict(PLAIN, static_top=10, static_ops="dpr"), "stat6_path": dict(PLAIN, **{**PATH, "static_top": 6}),
    "keep8_sym": dict(BASE, ob_keep=0.8, symmetric=1, max_depth=6, min_data=1),
}
ARMS = [(k, "lab", v) for k, v in VARIANTS.items()]
