"""What do averages, all labelled rows, and a choice about the pair columns bring, and does CatBoost get the same from them?

Every bag costs four fits. ``rotate`` lets three of the four members train on the validation rows and stop on training rows instead.
"""
from arms_i1 import ARMS as I1
from arms_k1 import BASE
from arms_wave1 import CAT_TD

LEAF = {a: p for a, _, p in I1}["L_full_node"]
R, NP, L, C = ["lab", BASE], ["lab", {**BASE, "ob_num": 0}], ["lab", LEAF], ["catboost", CAT_TD]
MIX = [R, NP, L, R]
ARMS = [("A_base", *R), ("A_nopair", *NP), ("A_race", "team", {"how": "race", "members": [R, NP]}),
        ("A_bag2", "bag", {"members": [R], "k": 2}), ("A_bag4", "bag", {"members": [R], "k": 4}), ("A_mix4", "bag", {"members": MIX, "k": 4}),
        ("A_turn4", "bag", {"members": [R], "k": 4, "rotate": 1}), ("A_mixturn4", "bag", {"members": MIX, "k": 4, "rotate": 1}), ("A_refit", "refit", {"member": R, "stretch": 1.2}),
        ("C_base", *C), ("C_bag4", "bag", {"members": [C], "k": 4}), ("C_turn4", "bag", {"members": [C], "k": 4, "rotate": 1}), ("C_refit", "refit", {"member": C, "stretch": 1.2})]
