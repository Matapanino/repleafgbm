"""The settings of i1 and i2 again where 3000 rounds cut somebody off: 10000 rounds and a patience of 5 / rate, for both sides."""
import math

from arms_g1 import ARMS as G1
from arms_i1 import ARMS as I1
from verdict_i1 import OURS

SIDE = {k: (f, p) for k, f, p in [*I1, *G1]}
CAT = ["cat_default", "cat_td"] + [k for k, _, _ in G1 if k.startswith("cat_tuned#")]


def longer(family, p):
    rate = p.get("learning_rate", 0.05) if family == "catboost" else p.get("lr", 0.05)
    names = ("iterations", "od_wait") if family == "catboost" else ("rounds", "patience")
    return {**p, names[0]: 10000, names[1]: math.ceil(5 / rate)}


ARMS = [(k, SIDE[k][0], longer(*SIDE[k])) for k in ["S_fn_cat", *OURS, *CAT]]
