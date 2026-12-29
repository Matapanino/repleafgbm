"""Acceptance run of the library with everything on: oblivious trees, pair columns, category sets, and the new ``linear_steps``.

``N_full`` against ``N_shipped`` is the question; one arm per part leaves that part out. ``P_line`` is the same model in the research trainer.
w1: the second table set, splits 9 and 10. w2: the development tables, splits 11 and 12.
"""
from arms_b1 import SHAPES
from arms_k1 import BASE
from arms_wave1 import CAT_TD

SETS = dict(level_cat_subsets=True, min_data_per_group=10)
FULL = {**SHAPES["obl"], **SETS, "split_pairs": 1.0, "linear_steps": 20}
LEAFWISE = {**SHAPES["const"], "min_data_per_group": 10, "split_pairs": 1.0, "linear_steps": 20}
ARMS = [("N_shipped", "repleaf", {}), ("N_full", "repleaf", FULL), ("N_nolines", "repleaf", {**FULL, "linear_steps": 0}), ("N_nopairs", "repleaf", {**FULL, "split_pairs": 0.0}),
        ("N_nosets", "repleaf", {**FULL, "level_cat_subsets": False, "min_data_per_group": 100}), ("N_leafwise", "repleaf", LEAFWISE),
        ("P_line", "lab", {**BASE, "node_line": 0, "glm_full": 0, "glm_pairs": 0}), ("C_td", "catboost", CAT_TD)]
