import numpy as np
import pandas as pd
from arms_c2 import ARMS
from verdict_c2 import judge


def test_a_step_rule_must_beat_the_plain_rates_and_clip_reads_regression_only():
    r = np.random.default_rng(0)
    gain = {"S_avg": -0.05, "S_rec1": -0.05, "S_lr10": -0.05, "L_avg": -0.05, "S_snr": -0.05}
    rows = [dict(dataset=f"t{i}", task="regression" if i < 13 else "binary", seed=s, arm=a,
                 test=np.exp(gain.get(a, 0) + (0.05 if i < 13 else -0.5) * (a == "S_clip") + 0.01 * r.normal())) for i in range(37) for s in (1, 2) for a, *_ in ARMS]
    df = pd.DataFrame(rows)
    assert {a: judge(df, a)[0] for a in ("S_avg", "S_rec1", "L_avg", "S_snr", "S_clip")} == {"S_avg": False, "S_rec1": False, "L_avg": True, "S_snr": True, "S_clip": False}
