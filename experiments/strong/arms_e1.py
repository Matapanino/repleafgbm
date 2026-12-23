"""Two helpers for what trees do poorly: straight lines, and evidence from very few rows.

``line``: component-wise linear steps before every tree (the idea of glmboost), only for columns whose
effect is straight. ``gen``: boosting starts from half the score of generative trees, which model how each
class produces its columns one after another; ``nb`` is the same with independent columns.
Seeds 1 and 2; ``S`` and ``L`` as in c1.
"""
from arms_c1 import L, S

LINE = dict(glm=20, glm_rate=0.1, glm_rank=1, glm_pure=0.85)
# trees grow only on what the lines leave over, and a node takes out its own line before it looks for a split
FULL = dict(LINE, glm_full=1)
NODE = dict(node_line=1)
GEN = dict(gen_start=1, gen_share=0.5, gen_smooth=50.0, gen_disc=0.5)
NB = dict(GEN, gen_depth=0)
ALONE = dict(gen_start=1, gen_share=1.0, lr=0.0)  # rate 0: the first round is kept
ARMS = [(k, "lab", v) for k, v in {
    "S": S, "L": L,
    "S_line": dict(S, **LINE), "S_line_raw": dict(S, **{**LINE, "glm_rank": 0}), "S_line_free": dict(S, **{**LINE, "glm_pure": 0.0}),
    "S_line_pairs": dict(S, **LINE, glm_pairs=1), "L_line": dict(L, **LINE), "L_line_pairs": dict(L, **LINE, glm_pairs=1),
    "S_full": dict(S, **FULL), "S_node": dict(S, **NODE), "S_full_node": dict(S, **FULL, **NODE, glm_pairs=1), "L_full_node": dict(L, **FULL, **NODE, glm_pairs=1),
    "S_nb": dict(S, **NB), "S_gen": dict(S, **GEN), "S_gen0": dict(S, **{**GEN, "gen_disc": 0.0}), "S_nb_col": dict(S, gen_col=1, gen_depth=0, gen_smooth=50.0), "L_nb": dict(L, **NB),
    "S_line_nb": dict(S, **LINE, **NB, glm_pairs=1),
    # the starting models without any tree, for reading only
    "nb_alone": dict(S, **{**NB, **ALONE}), "gen_alone": dict(S, **{**GEN, **ALONE}),
}.items()]
