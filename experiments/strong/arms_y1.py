"""Tables with real categories: ordered statistics of the target, with and without crosses; and a ridge that keeps its worth in rows.

Every part is alone on the recipe at its plain rate. The CatBoost arms only explain: defaults, without crosses, and without statistics where
a column has at most 255 levels.
"""
from arms_k1 import BASE

MANY = dict(cat_many=1)
ARMS = [("Y_base", "lab", BASE), ("Y_many", "lab", {**BASE, **MANY, "@only": "many"}),
        ("Y_ts1", "lab", {**BASE, **MANY, "ts": 1, "@only": "cat"}), ("Y_ts2", "lab", {**BASE, **MANY, "ts": 2, "@only": "cat"}),
        ("Y_l2", "lab", {**BASE, "l2_rows": 1, "@only": "class"}),
        ("C_all", "catboost", {}), ("C_nocross", "catboost", {"max_ctr_complexity": 1}), ("C_onehot", "catboost", {"max_ctr_complexity": 1, "one_hot_max_size": 255})]
