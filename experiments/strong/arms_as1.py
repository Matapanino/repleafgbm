"""as1 and as2 use independent fits of the same recipe on splits 2 and 3."""

from arms_final import RECIPE

BASE = dict(RECIPE, cat_shuffle=1)
FOUR = dict(miss_alone=1, cat_all=1, dir_learn=1, line_sum=1)
ARMS = [
    ("order", "lab", RECIPE),
    ("base", "lab", BASE),
    ("miss", "lab", dict(BASE, miss_alone=1)),
    ("all", "lab", dict(BASE, cat_all=1)),
    ("dir", "lab", dict(BASE, dir_learn=1)),
    ("dir0", "lab", dict(BASE, dir_learn=2)),
    ("sum", "lab", dict(BASE, line_sum=1)),
    ("sum0", "lab", dict(BASE, line_sum=2)),
    ("four", "lab", BASE | FOUR),
]
