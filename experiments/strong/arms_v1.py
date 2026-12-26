"""How to win large on more tables: pair columns that do not hurt, lines in the leaves, a log link, repeated numbers as names, m-of-n questions.

v1: the second table set, splits 7 and 8. v2: the development tables, splits 9 and 10.
"""
from arms_i1 import ARMS as I1
from arms_k1 import BASE, IDEAS
from arms_wave1 import CAT_TD

LEAFWISE = {a: p for a, _, p in I1}["L_full_node"]
TWO = IDEAS["two"]
v = lambda **kw: {**BASE, **kw}
log = lambda *m: ("log", {"member": list(m)})
ARMS = [("V_base", "lab", BASE),
        # pair columns: none, charged for their number of cuts, checked on the rows outside the sample (per level, running)
        ("V_nopair", "lab", v(ob_num=0, glm_pairs=0)), ("V_charge", "lab", v(gain_charge=1.0)), ("V_honest", "lab", v(ob_honest=1)), ("V_run", "lab", v(ob_honest=2)),
        # lines: also in the leaves, flat outside the node with a ridge in rows, only the simple ones before each tree, none inside nodes
        ("V_leaf", "lab", v(leaf_line=1, line_clip=1, line_scale=1)), ("V_clip", "lab", v(line_clip=1, line_scale=1)), ("V_line", "lab", v(node_line=0, glm_full=0, glm_pairs=0)), ("V_nonode", "lab", v(node_line=0)),
        # two-level columns as numbers, and where that gain comes from
        ("V_two", "lab", {**BASE, **TWO, "@only": "two"}), ("V_two_nopair", "lab", {**BASE, **TWO, "ob_num": 0, "glm_pairs": 0}), ("V_two_sums", "lab", {**BASE, **TWO, "ob_ops": 0, "ob_nnz": 6}),
        ("V_names", "lab", v(num_cat=1)), ("V_log", *log("lab", BASE)), ("V_leafwise", "lab", LEAFWISE),
        ("C_td", "catboost", CAT_TD), ("C_log", *log("catboost", CAT_TD))]
