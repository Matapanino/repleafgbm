"""Tables with real categories: ordered statistics of the target, with and without crosses; and a ridge that keeps its worth in rows.

The statistics come on top of ``cat_many`` and are judged against it; ``Y_ts1_alone`` is read on tables with more than 250 levels only.
The CatBoost arms only explain: defaults, without crosses, and without statistics where a column has at most 255 levels.
"""
from arms_k1 import BASE

MANY = dict(cat_many=1)
ARMS = [("Y_base", "lab", BASE), ("Y_many", "lab", {**BASE, **MANY, "@only": "many"}),
        ("Y_ts1", "lab", {**BASE, **MANY, "ts": 1, "@only": "cat"}), ("Y_ts2", "lab", {**BASE, **MANY, "ts": 2, "@only": "cat"}),
        ("Y_ts1_alone", "lab", {**BASE, "ts": 1, "@only": "many"}),
        ("Y_l2", "lab", {**BASE, "l2_rows": 1, "@only": "class"}), ("Y_l2_cap", "lab", {**BASE, "l2_rows": 1, "leaf_clip": 4.0, "@only": "class"}),
        ("Y_l2_four", "lab", {**BASE, "l2_rows": 2, "leaf_clip": 4.0, "@only": "class"}),
        ("C_all", "catboost", {}), ("C_nocross", "catboost", {"max_ctr_complexity": 1}), ("C_onehot", "catboost", {"max_ctr_complexity": 1, "one_hot_max_size": 255})]
