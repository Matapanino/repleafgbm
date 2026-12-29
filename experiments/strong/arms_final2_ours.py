"""Our side of ``arms_final2``, in kernels of its own: the two sides share no fit, and a cell takes half as long."""
from arms_final2 import ARMS as BOTH

ARMS = [a for a in BOTH if a[1] != "search"]
