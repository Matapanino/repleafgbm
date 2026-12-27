"""Our one setting of both final comparisons with relabelled category codes, on their own tables and splits (LOG.md, as1 and as2, point 4)."""
from arms_final import RECIPE

ARMS = [("E_slow_refit_relabelled", "refit", {"member": ["lab", dict(RECIPE, cat_shuffle=1)], "stretch": 1.2})]
