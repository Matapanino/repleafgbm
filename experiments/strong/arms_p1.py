"""Acceptance run of the library's `level_cat_subsets` (ADR 0016) on the tables of the second set that have categories."""
from arms_b1 import SHAPES

OBL, SYM = SHAPES["obl"], dict(SHAPES["obl"], grow_policy="symmetric")
SETS, SETS100 = dict(level_cat_subsets=True, min_data_per_group=10), dict(level_cat_subsets=True)
ARMS = [("rl_sym", "repleaf", SYM), ("rl_sym_sets", "repleaf", {**SYM, **SETS}), ("rl_sym_sets100", "repleaf", {**SYM, **SETS100}),
        ("rl_obl", "repleaf", OBL), ("rl_obl_sets", "repleaf", {**OBL, **SETS}), ("rl_obl_sets100", "repleaf", {**OBL, **SETS100}),
        ("rl_obl_pairs", "repleaf", dict(OBL, split_pairs=1.0)), ("rl_obl_pairs_sets", "repleaf", dict(OBL, split_pairs=1.0, **SETS))]
