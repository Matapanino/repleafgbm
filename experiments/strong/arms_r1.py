"""Why does the library's port of the category sets gain less than the prototype? The prototype on the tables and splits of p1, with and without lines."""
from arms_i1 import ARMS as I1

P = {a: p for a, _, p in I1}
CAT = {k: P["S_fn_cat"][k] for k in ("sym_cat", "cat_min_group")}
ARMS = [("S", "lab", P["S"]), ("S_cat", "lab", {**P["S"], **CAT}), ("S_full_node", "lab", P["S_full_node"]), ("S_fn_cat", "lab", P["S_fn_cat"])]
