"""Better defaults for the library (LOG.md, df1): from the released defaults to every part on, and the rivals' defaults for scale. Rate 0.05, early stopping."""
from arms_b1 import SHAPES
from arms_wave1 import CAT_TD
from arms_w1 import FULL

PLAIN = {**SHAPES["const"], "min_data_per_group": 10}
OBL = {**FULL, "split_pairs": 0.0, "linear_steps": 0}
ARMS = [("shipped", "repleaf", {}), ("plain", "repleaf", PLAIN), ("plain_parts", "repleaf", {**PLAIN, "split_pairs": 1.0, "linear_steps": 20}),
        ("obl", "repleaf", OBL), ("obl_lines", "repleaf", {**OBL, "linear_steps": 20}), ("obl_pairs", "repleaf", {**OBL, "split_pairs": 1.0}), ("full", "repleaf", FULL),
        ("C_default", "catboost", {}), ("C_td", "catboost", CAT_TD), ("L_default", "lightgbm", {}), ("X_default", "xgboost", {})]
