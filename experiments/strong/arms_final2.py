"""The second final comparison: the best of eight frozen settings of ours against the best of 20 CatBoost settings, on 100 tables that nobody has fitted.

Both sides choose on the validation rows, then train the choice again at half its rate and refit it on all labelled rows.
``P8_slow_refit`` against ``C_half_refit`` is the comparison; the other arms only describe it. Fits that arms share in a cell are done once.
"""
from arms_final import SEARCH
from arms_k1 import BASE
from arms_pk1 import pick, slow

ARMS = [("P8_slow_refit", *pick(8)), ("E_slow_refit", "refit", {"member": slow(BASE), "stretch": 1.2})]
ARMS += [(name, "search", {**SEARCH, "n": n, "then": then}) for name, n, then in (("C_half_refit", 20, "half refit"), ("C_best", 20, ""), ("C8_half_refit", 8, "half refit"))]
