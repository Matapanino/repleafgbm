"""The frozen rules, with made-up losses only."""

import numpy as np
import pandas as pd
import pytest


def test_rules():
    from verdict_as1 import decide

    enough = np.full((141, 2), -0.02)
    small = enough / 4
    for x, result in [(enough, "enough"), (small, "real but small")]:
        assert decide(x) == result
        assert decide(x, x * 0.5) == result
        assert decide(x, x) == "no"
        assert decide(x, x * 2) == "no"
        close = x.copy()
        close[0] += 0.01
        assert decide(x, close) == "no"
        wrong = x.copy()
        wrong[:, 1] *= -0.5
        assert decide(wrong) == "no"
        wrong = x.copy()
        wrong[70:] = 0.001
        assert decide(wrong) == "no"
    only = np.zeros_like(enough)
    only[0] = -3
    assert decide(only) == "no"
    assert decide(-small) == "no"
    assert decide(np.zeros_like(small)) == "no"


def test_both_runs(capsys):
    import verdict_as1 as v

    rows = [
        dict(
            dataset=n,
            task=t,
            seed=s,
            arm=a,
            test=0.97 if a == "four" else 0.99,
            guess=1,
            many=i % 2 == 0,
            split_counts=dict(levels=1, all=0, dir=0, sum=0, miss_only=0, miss_right=0),
        )
        for i, (n, t) in enumerate(v.tables().items())
        for s in (2, 3)
        for a in v.NAMES
    ]
    assert len(rows) == 141 * 2 * 9
    d = pd.DataFrame(rows)
    for bad in [
        d[:-1],
        d[: 91 * 18],
        pd.concat([d, d[:1]]),
        d.assign(error="failed"),
        d.assign(test=np.nan),
    ]:
        with pytest.raises(ValueError):
            v.report(bad)
        assert not capsys.readouterr().out
    v.report(d)
    text = capsys.readouterr().out
    assert "continue" in text and "four" in text and "rerun" not in text
    d.loc[d.arm == "four", "test"] = 0.99
    d.loc[(d.arm == "order") & d.many, "test"] = 0.984
    v.report(d)
    text = capsys.readouterr().out
    assert "rerun" in text and "ends" in text
