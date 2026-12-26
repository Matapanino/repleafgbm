import arms_i1
import arms_i2
import numpy as np
import pandas as pd
import verdict_i1 as V
from arms_f2 import ARMS as F2


def frame(losses, r2=0.75):
    return pd.DataFrame([dict(dataset=t, seed=s, arm=a, task="regression", n=100, test=v, test2=r2, valid=v) for (t, s, a), v in losses.items()])


def test_what_passed_is_carried_over_unchanged():
    f2, i1 = {k: v for k, _, v in F2}, {k: v for k, _, v in arms_i1.ARMS}
    assert all(i1[k] == f2[k] for k in arms_i1.KEEP)
    assert {k for k in i1["S_safe_cat"] if i1["S_safe_cat"][k] != f2["S_fn_smooth_safe"].get(k)} <= set(arms_i1.CAT)
    assert dict(i1["S_safe_lr025"], lr=f2["S_fn_smooth_safe"].get("lr")) == dict(f2["S_fn_smooth_safe"], lr=f2["S_fn_smooth_safe"].get("lr"))
    names = [k for k, *_ in arms_i1.ARMS] + [k for k, *_ in arms_i2.ARMS]
    assert len(names) == len(set(names)) and set(V.CATS) <= set(names) and set(V.OURS) <= set(names)


def test_the_floor_is_one_percent_of_a_constant_guess_and_tames_perfect_tables():
    # R2 of 0.75 means the constant guess loses twice as much
    d = V.with_floor(frame({("a", 3, "S_full_node"): 1.0, ("a", 3, "x"): 2.0}), {"a": 0})
    assert np.allclose(sorted(d.test), [1.02, 2.02])
    d = V.with_floor(frame({("a", 3, "S_full_node"): 1e-4, ("a", 3, "x"): 5e-4}, r2=1 - 1e-8), {"a": 0}).set_index("arm").test
    assert np.isclose(d["x"] / d["S_full_node"], (5e-4 + 0.01) / (1e-4 + 0.01)) and d["x"] / d["S_full_node"] < 1.05


def test_states():
    ix = pd.MultiIndex.from_product([range(20), [3, 4]])
    noise = np.repeat(np.random.default_rng(0).normal(size=20), 2)
    assert V.state(V.summary(pd.Series(-0.02 + 0.001 * noise, ix))) == "HOLDS"
    assert V.state(V.summary(pd.Series(-0.002 + 0.05 * (noise - noise.mean()), ix))) == "leans"
    assert V.state(V.summary(pd.Series(np.tile([-0.05, 0.01], 20), ix))) == "no"
