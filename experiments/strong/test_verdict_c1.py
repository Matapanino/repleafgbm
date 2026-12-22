import numpy as np
import pandas as pd
from arms_c1 import ARMS
from verdict_c1 import REFS, judge

NAMES = [f"t{i}" for i in range(33)] + ["vehicle", "Moneyball", "visualizing_soil", "SGEMM_GPU"]


def frame(effect):
    r = np.random.default_rng(0)
    return pd.DataFrame([dict(dataset=d, seed=s, arm=a, test=np.exp(effect(a, d) + 0.01 * r.normal())) for d in NAMES for s in (1, 2) for a, *_ in ARMS])


def test_every_arm_has_a_rule_and_equal_arms_do_not_pass():
    named = {a for a, *_ in ARMS}
    assert set(REFS) | {"sym", "L", "S_bag3", "cats_race", "cats_mean", "cat_default", "cat_td", "lgb_td"} == named
    df = frame(lambda a, d: 0.0)
    assert sum(judge(df, a, NAMES[:5])[0] for a in REFS) <= 3


def test_rules_ask_for_what_the_log_says():
    gain = {"S_oob1": -0.05, "S_rand": -0.05, "S_mid": -0.05, "L_evid1": -0.05, "L_deep": -0.05, "S_every": -0.05, "S_back": -0.05}
    extra = {("S_mid", "visualizing_soil"): -0.3, ("S_back", "SGEMM_GPU"): 0.5}
    df = frame(lambda a, d: gain.get(a, 0) + extra.get((a, d), 0))
    got = {a: judge(df, a)[0] for a in gain}
    assert got == {"S_oob1": True, "S_rand": False, "S_mid": True, "L_evid1": False, "L_deep": True, "S_every": True, "S_back": False}


def test_a_gain_on_the_suggesting_tables_alone_is_not_enough():
    df = frame(lambda a, d: -1.0 if a == "S_back" and d in ("vehicle", "Moneyball") else (-0.004 if a == "S_back" and d < "t2" else 0.0))
    assert not judge(df, "S_back")[0]
