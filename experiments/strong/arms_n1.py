"""Do the two ideas that passed k1 repeat, alone and together, and are the corrections worth carrying? n1: new splits; n2: the second table set."""
from arms_k1 import BASE, IDEAS

KEEP = dict(glm_exact=2, nan_learn=1, sym_cat=2, ob_edges=1)  # the corrections that did no harm in k1
TWO, SLOW = IDEAS["two"], IDEAS["slow"]
ARMS = [("N_base", "lab", BASE), ("N_two", "lab", {**BASE, **TWO, "@only": "two"}), ("N_slow", "lab", {**BASE, **SLOW}), ("N_both", "lab", {**BASE, **TWO, **SLOW}),
        ("N_keep", "lab", {**BASE, **KEEP}), ("N_keep_both", "lab", {**BASE, **KEEP, **TWO, **SLOW})]
