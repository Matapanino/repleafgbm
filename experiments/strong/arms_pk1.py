"""Does a choice among eight of our own settings help, when both sides are chosen on validation? On the cells of u1, where the best of 20 CatBoost settings is known,
and on two more splits of the same tables.

The recipe and seven of the shapes of v1/v2. Which seven was decided on the first table set alone (v2), one after the other by what each adds to the choice.
The chosen setting is then treated as the recipe is: half the rate, and a refit on all labelled rows.
"""
from arms_k1 import BASE, IDEAS
from arms_v1 import ARMS as V1

ORDER = ("base", "charge", "two_sums", "leafwise", "names", "leaf", "nopair", "run")
SHAPES = [next(p for a, _, p in V1 if a == f"V_{n}") for n in ORDER]
slow = lambda p: ["lab", {**p, **IDEAS["slow"]}]
pick = lambda n: ("choose", {"members": [["lab", p] for p in SHAPES[:n]], "then": [slow(p) for p in SHAPES[:n]], "stretch": 1.2})
assert SHAPES[0] == BASE

ARMS = [(f"P_{n}", "lab", p) for n, p in zip(ORDER, SHAPES)]
ARMS += [("E_slow_refit", "refit", {"member": slow(BASE), "stretch": 1.2}), ("P4_slow_refit", *pick(4)), ("P8_slow_refit", *pick(8))]
