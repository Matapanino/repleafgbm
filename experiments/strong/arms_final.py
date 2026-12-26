"""The final comparison: the frozen recipe, one setting, against the best of 20 CatBoost settings, on the 50 tables kept back.

Both sides get half the rate and a refit on all labelled rows. Round limits: 10000 for the search, 20000 at half the rate, patience 5 / rate (CatBoost met them on 8 tables, see LOG.md).
``E_slow_refit`` against ``C_half_refit`` is the comparison; the other arms only describe it.
"""
from arms_k1 import BASE
from arms_rivals_tuned import CATBOOST, N_TRIALS
from arms_wave1 import CAT_TD

RECIPE = {**BASE, "lr": 0.025, "patience": 200, "rounds": 20000}
SEARCH = dict(key="@key", first=[{}, CAT_TD], space={**CATBOOST, "learning_rate": ("log", 0.005, 0.1)}, n=N_TRIALS, rounds=10000)
ARMS = [("E_slow_refit", "refit", {"member": ["lab", RECIPE], "stretch": 1.2}), ("E_slow", "lab", RECIPE), ("E_base", "lab", BASE)]
ARMS += [(name, "search", {**SEARCH, "then": then}) for name, then in
         (("C_best", ""), ("C_refit", "refit"), ("C_half", "half"), ("C_half_refit", "half refit"), ("C_top5", "top5"))]
