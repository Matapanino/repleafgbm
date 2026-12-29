"""Lines inside trees, second design: three ways to take out what is straight, and cuts that see a change of slope.

``slope``: a cut is also scored by how much the slope of one column differs between its sides.
``joint``: before each tree one ridge over all columns, minus those whose effect next to the others is bent.
``T``: a node's line gets a step of its own, as large as its evidence; ``Troot`` allows that at the root only.
Seeds 1 and 2; ``S`` and ``L`` as in c1. ``S_node``, ``S_line`` and ``S_full`` of e1 are the simpler controls.
"""
from arms_c1 import L, PATH, S
from arms_e1 import FULL

SLOPE = dict(node_line=1, slope_split=1)
JOINT = dict(glm_joint=2, glm_rate=0.1, glm_rank=1)
T = dict(node_line=8, line_step=1.0, line_rank=1, line_veto=1)
TROOT = dict(T, line_depth=0)
ARMS = [(k, "lab", v) for k, v in {
    "S": S, "L": L,
    "S_slope": dict(S, **SLOPE), "S_T": dict(S, **T), "S_Troot": dict(S, **TROOT), "S_Troot_slope": dict(S, **{**SLOPE, **TROOT}),
    "S_joint": dict(S, **JOINT), "S_joint_slope": dict(S, **JOINT, **SLOPE),
    "S_full100": dict(S, **{**FULL, "glm": 100}), "S_full_slope": dict(S, **FULL, **SLOPE),
    # lines on raw values stay in the leaves, where bins cannot follow them
    "S_joint_path": dict(S, **PATH, **JOINT), "S_joint_slope_path": dict(S, **PATH, **JOINT, **SLOPE),
    "L_joint": dict(L, **JOINT), "L_T": dict(L, **T),
}.items()]
