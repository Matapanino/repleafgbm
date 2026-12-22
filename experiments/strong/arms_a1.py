"""First launched screen: wave 1 plus the six most promising arms drafted for waves 3 and 4."""
from arms_wave1 import ARMS as WAVE1
from arms_wave3 import VARIANTS as W3
from arms_wave4 import VARIANTS as W4

EXTRA = {**{k: W3[k] for k in ("keep8", "keep8_n2", "keep8_path", "stat6_dp")}, **{k: W4[k] for k in ("warm_const", "path_l8")}}
ARMS = WAVE1 + [(k, "lab", v) for k, v in EXTRA.items()]
