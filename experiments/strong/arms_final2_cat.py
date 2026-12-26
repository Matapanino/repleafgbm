"""CatBoost's side of ``arms_final2``; see ``arms_final2_ours``."""
from arms_final2 import ARMS as BOTH

ARMS = [a for a in BOTH if a[1] == "search"]
