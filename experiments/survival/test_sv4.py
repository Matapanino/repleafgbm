"""Fourth comparison: the second score on top of the fold models."""
import models as M
import numpy as np
import pytest
import verdict_sv4 as V
from arms_sv4 import ARMS, START, TWO
from smoke import table

ntr, nva = 240, 80


def test_one_score_is_averaged_as_before_the_second_was_added():
    """The mean written out by hand: known rows from the model that did not see them, new rows from all four."""
    X, cat, y = table(3, 420)
    n = ntr + nva
    raw, info = M.fit_rotate(dict(member=["repleaf", START]), X, cat, y, ntr, nva, 5)
    fold, want, new = M.quarters(y[:n], 5, 4), np.empty(n), []
    for k in range(4):
        order = np.r_[np.flatnonzero(fold != k), np.flatnonzero(fold == k), np.arange(n, len(y))]
        s = M.fit_repleaf(dict(START), X[order], cat, y[order], (fold != k).sum(), (fold == k).sum(), 5)[0]
        s = s - s[:n].mean()
        want[fold == k] = s[(fold != k).sum():n]
        new.append(s[n:])
    np.testing.assert_allclose(raw, np.r_[want, np.mean(new, 0)], atol=1e-12)
    assert "curves" not in info


def test_both_scores_are_averaged_and_the_curves_share_one_clock_and_one_baseline():
    X, cat, y = table(8, 460)
    n, at = ntr + nva, np.quantile(np.abs(y), [0.2, 0.5, 0.8])
    raw, info = M.fit_rotate(dict(member=["two_heads", TWO]), X, cat, y, ntr, nva, 1)
    assert raw.shape == (460, 2) and info["rounds"] > 0 and np.ptp(raw[:, 1]) > 0
    clock = M.TwoHeads(0.5)
    clock.init_score(y[:n])
    curves = info["curves"](np.arange(len(y)), at)
    np.testing.assert_allclose(curves, M.two_head_curves(y[:n], raw[:n], raw, clock, at))
    assert (np.diff(curves, axis=1) <= 0).all() and (curves > 0).all()


def test_test_rows_do_not_change_the_fit():
    X, cat, y = table(9, 420)
    z = y.copy()
    z[ntr + nva:] = -z[ntr + nva:][::-1]
    a, b = (M.fit_rotate(dict(member=["two_heads", TWO]), X, cat, t, ntr, nva, 1)[0] for t in (y, z))
    np.testing.assert_array_equal(a, b)


def test_the_repair_works_when_nothing_changes_with_time():
    slopes = []
    for seed in range(6):
        r = np.random.default_rng(seed)
        X = r.normal(size=(500, 8))
        f = X @ np.array([0.5, -0.4, 0.3, 0.2, 0, 0, 0, 0])
        t, c = (r.exponential(1, 500) * np.exp(-f)) ** (1 / 1.2) * 10, r.exponential(20, 500)
        y = np.where(t <= c, np.maximum(t, 1e-3), -np.maximum(c, 1e-3))
        slopes.append(M.run("rotate", dict(member=["two_heads", TWO]), X, [0] * 8, y, 225, 75, seed)["slope"])
    assert np.mean(slopes) > 0.85, slopes


def test_every_arm_runs_and_every_comparison_of_the_verdict_exists():
    names = [a[0] for a in ARMS]
    assert len(set(names)) == len(names) and {n for pair in V.PAIRS for n in pair} == set(names)
    X, cat, y = table(1, 420)
    out = {name: M.run(family, p, X, cat, y, ntr, nva, 0) for name, family, p in ARMS}
    assert all(np.isfinite([o["c"], o["ibs"], o["nll"], o["rounds"]]).all() and o["c"] > 0.6 for o in out.values())
    assert len({o["ibs"] for o in out.values()}) == len(names)  # no two arms are the same fit


def made_up(effect, seed=0):
    import pandas as pd

    r, rows = np.random.default_rng(seed), []
    for t in range(30):
        for arm, *_ in ARMS:
            i, c = effect.get(arm, (0, 0))
            rows.append(dict(table=f"t{t}", seed=20, arm=arm, fold=0, failed=False, events=100 if t < 13 else 1000, ibs=0.15 * np.exp((i + 0.1 * r.normal()) / 100), ibs_km=0.2, c=0.7 + (c + 0.05 * r.normal()) / 100, nll=1.0, uno=0.7))
    return pd.DataFrame(rows)


GAIN, MORE = (-0.7, 0.4), (-1.1, 0.6)
AS_SV3 = dict(start_rotate=GAIN, rotate_placebo=GAIN, rotate_eight=GAIN, cv_two_heads=(-0.95, 0.5), rotate_two_heads=MORE)


@pytest.mark.parametrize("change, words", [
    ({}, ("1: the second score is an option of the mean", "4: four", "5: the fold models stay", "6: chance is small")),
    (dict(cv_two_heads=(-1.6, 0.9)), ("1: the second score is an option of one model",)),
    (dict(rotate_two_heads=GAIN), ("2: the second score is an option of one model",)),
    (dict(rotate_two_heads=GAIN, cv_two_heads=GAIN), ("3: no second score",)),
    (dict(rotate_two_heads=(-1.1, 0.0), cv_two_heads=(-1.1, 0.0)), ("3: no second score",)),  # better curves bought with a worse order
    (dict(rotate_eight=(-0.95, 0.5)), ("4: eight",)),
    (dict(rotate_eight=(-0.76, 0.44)), ("4: four",)),  # better, but not worth twice the time
    (dict(rotate_placebo=(-1.3, 0.8)), ("3: no second score", "4: four", "6: chance is large")),
    (dict(start_rotate=(0, 0)), ("5: the fold models are not confirmed", "6: chance is large")),
    (dict(ridge_all=MORE), ("3: no second score", "4: four", "5: the fold models are not confirmed")),
])
def test_the_verdict_takes_the_branches_that_were_written_down(change, words):
    said = "\n".join(V.decide(V.read(made_up({**AS_SV3, **change}), V.PAIRS)))
    assert all(w in said for w in words), said


def test_every_table_of_answers_can_be_read_and_nothing_is_recommended_against_the_rules():
    import pandas as pd

    index = pd.MultiIndex.from_tuples([(*pair, g) for pair in V.PAIRS for g in ("all", "<500", ">=500")])
    r, seen = np.random.default_rng(0), set()
    for _ in range(4000):
        t = pd.DataFrame(r.random((len(index), 2)) < [r.choice([0.3, 0.7, 0.95]), r.choice([0.02, 0.2])], index=index, columns=["beats", "worse"]).assign(dI=r.normal(-0.1, 0.1, len(index)))
        said = V.decide(t)
        ask = lambda a, b, g="all", what="beats": bool(t.loc[(a, b, g), what])  # noqa: E731
        seen |= {x[:24] for x in said}
        draws = [V.ONE, V.DRAW] if ask(V.ONE, V.DRAW) or ask(V.DRAW, V.ONE) else [V.ONE]
        for line, arm in ((said[0], V.BOTH if said[0][0] == "1" else V.SECOND if said[0][0] == "2" else None), (said[1], V.EIGHT if "eight" in said[1] else None)):
            if arm:
                assert ask(arm, "start") and ask(arm, "ridge_all") and all(ask(arm, b) and not ask(arm, b, "<500", "worse") and not ask(arm, b, ">=500", "worse") for b in draws), line
        assert ("large" in said[3]) == (len(draws) == 2) and ("stay" in said[2]) == all(ask(a, b) for a in (V.ONE, V.DRAW) for b in ("start", "ridge_all"))
    assert {x[0] for x in seen} == set("123456") and len(seen) >= 9, seen
