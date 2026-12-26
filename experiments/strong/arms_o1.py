"""Do columns with two categories need the guard on rare categories? o1: development tables with categories; o2: those of the second set."""
ARMS = [("rl_shipped", "repleaf", {})] + [(f"two_{k}", "repleaf", dict(few_levels=k)) for k in ("column", "node", "missing", "rest")]
