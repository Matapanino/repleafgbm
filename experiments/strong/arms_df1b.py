"""The confirmation of df1's candidate on 91 other tables, category codes relabelled for every arm (LOG.md, df1b)."""
from arms_df1 import ARMS as ALL

ARMS = [(a, f, {**p, "@relabel": True}) for a, f, p in ALL if a in ("shipped", "obl_pairs", "obl", "C_default")]
