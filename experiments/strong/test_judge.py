import json

import judge
import numpy as np


def test_the_choice_uses_validation_only_and_needs_every_arm(tmp_path):
    rows = [dict(dataset="a", seed=3, arm="x", valid=1.0, test=2.0), dict(dataset="a", seed=3, arm="y", valid=0.9, test=3.0),
            dict(dataset="b", seed=3, arm="x", valid=1.0, test=2.0), dict(dataset="b", seed=3, arm="y", valid=0.5, test=1.0, error="died")]
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = judge.choose(judge.load([p]), ["x", "y"])
    assert s.to_dict() == {("a", 3): np.log(3.0)}


def test_one_vote_per_table():
    import pandas as pd
    ix = pd.MultiIndex.from_tuples([("a", 3), ("a", 4), ("b", 3)], names=["dataset", "seed"])
    r = judge.compare(pd.Series([0.0, 0.2, -0.3], index=ix), pd.Series(0.0, index=ix))
    assert r["n"] == 2 and np.isclose(r["mean"], 100 * np.expm1(-0.1)) and r["win"] == 0.5
