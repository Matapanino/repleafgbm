"""The library's side of the second question in LOG.md's final comparison: ``N_full`` of w1, treated as the others are (half the rate, refit on all labelled rows). One setting, fixed before the tables were fitted."""
from arms_k1 import IDEAS
from arms_w1 import FULL

SLOW = dict(learning_rate=IDEAS["slow"]["lr"], early_stopping_rounds=IDEAS["slow"]["patience"], n_estimators=IDEAS["slow"]["rounds"])
ARMS = [("N_full_slow_refit", "refit", {"member": ["repleaf", {**FULL, **SLOW}], "stretch": 1.2})]
