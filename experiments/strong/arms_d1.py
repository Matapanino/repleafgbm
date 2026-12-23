"""Trees that bend: soft splits whose cuts and widths are learned after the greedy growth.

``S`` and ``sym`` as in c1; ``C`` is the leaf-wise pair tree of ``L`` with constant leaves, because
bent trees and linear leaves are two answers to the same weakness. Seeds 1 and 2.
"""
from arms_c1 import L, S
from arms_wave1 import LEVERS

BEND = dict(soft=0.08, soft_tune=4)
AUTO = dict(BEND, soft_auto=1)
C = dict({k: v for k, v in L.items() if k not in ("min_linear", "lin_scale", "lin_select", "l2_lin")}, leaf=0)
FLAT = dict(S, max_depth=4)
ARMS = [(k, "lab", v) for k, v in {
    "S": S, "S_soft1": dict(S, soft=0.01), "S_soft3": dict(S, soft=0.03), "S_tune3": dict(S, soft=0.03, soft_tune=4), "S_tune8": dict(S, **BEND), "S_auto": dict(S, **AUTO),
    "C": C, "C_soft3": dict(C, soft=0.03), "C_auto": dict(C, **AUTO),
    "sym": LEVERS["const_sym"], "sym_auto": dict(LEVERS["const_sym"], **AUTO, subsample=0.8), "D4": FLAT, "D4_auto": dict(FLAT, **AUTO)}.items()]
