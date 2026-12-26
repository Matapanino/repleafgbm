"""Third comparison: one model on every known row, rounds learned by cross-fitting."""
import importlib

import models as M
import numpy as np
import pytest
import verdict_sv3 as V
from repleafgbm.core.survival import cox_deviance
from smoke import table

START = dict(loss="coxmm", log_leaf=True, start="crossfit")
TWO = dict(s=0.5, log_leaf=True, one_head=True, start=True)
ntr, nva = 240, 80


def spied(p, paths):
    """Fit with a made-up member that adds 1000 to every row it learned from and records its calls."""
    calls, y = [], table(7, 400)[2]

    def spy(q, X, cat, y, ntr, nva, seed):
        calls.append(dict(q, learned=X[:ntr, 0].astype(int), held=X[ntr:ntr + nva, 0].astype(int), last=nva == 0))
        k = len(calls) - 1
        return np.where(np.arange(len(y)) < ntr, 1000.0, 0.0) + X[:, 0] / 1000, dict(rounds=int(np.argmin(paths[k])), path=paths[k]) if nva else dict(rounds=q["rounds"])

    M.MODELS["spy"] = spy
    try:
        raw, info = M.fit_refit(dict(p, member=["spy", dict(p.get("q", {}))]), np.arange(400.0)[:, None] * np.ones(2), [0, 0], y, ntr, nva, 0)
    finally:
        del M.MODELS["spy"]
    return raw, info, calls


def test_the_mean_loss_of_all_parts_decides_and_may_say_no_trees():
    assert M.pooled_rounds([[5, 4, 3, 4], [5, 4, 4.5, 6]]) == 2
    assert M.pooled_rounds([[1, 2, 3], [1, 1.5, 0.9]]) == 0
    assert M.pooled_rounds([[3, 2], [3, 2.9, 2.5, 2.0]]) == 3  # the part that stopped keeps its last loss


def test_the_last_model_learns_from_every_known_row_and_no_known_row_is_scored_by_a_model_that_saw_it():
    raw, info, calls = spied({}, [[5, 3, 4]] * 4)
    assert len(calls) == 5 and [c["last"] for c in calls] == [False] * 4 + [True]
    assert sorted(calls[-1]["learned"]) == list(range(ntr + nva)) and calls[-1]["rounds"] == info["rounds"] == 1
    assert sorted(np.concatenate([c["held"] for c in calls[:-1]])) == list(range(ntr + nva))
    assert max(c["learned"].max() for c in calls) < ntr + nva  # never a test row
    assert np.ptp(raw[:ntr + nva]) < 20  # the 1000 of learned rows is nowhere: a held-out row sits 750 below the mean of its model
    np.testing.assert_allclose(np.diff(raw[ntr + nva:]), 1e-3, atol=1e-9)


def test_with_one_split_only_its_validation_rows_are_unseen():
    raw, info, calls = spied(dict(folds=1, rule="mean"), [[5, 3, 2, 4]])
    assert len(calls) == 2 and list(calls[0]["learned"]) == list(range(ntr)) and calls[1]["rounds"] == info["rounds"] == 2
    assert raw[ntr:ntr + nva].max() < raw[:ntr].min()


def test_copies_differ_only_in_their_random_numbers_and_a_placebo_draws_other_quarters():
    _, _, calls = spied(dict(copies=4), [[5, 3, 4]] * 4)
    assert [c.get("shift", 0) for c in calls[4:]] == [0, 1000, 2000, 3000]
    _, _, other = spied(dict(split=1000, q=dict(shift=1000)), [[5, 3, 4]] * 4)
    assert all(c["shift"] == 1000 for c in other) and list(other[0]["held"]) != list(calls[0]["held"])


def test_the_path_begins_without_trees_and_its_lowest_point_is_the_best_round():
    X, cat, y = table(3, 500)
    for family, q in (("repleaf", START), ("two_heads", TWO)):
        raw, info = M.MODELS[family](dict(q), X, cat, y, 300, 100, 1)
        path = info["path"]
        assert 1 + int(np.argmin(path[1:])) == info["rounds"] and min(path[1:]) == pytest.approx(info["valid"])
        linear = M.crossfit_ridge(X, cat, y, 300, 1)[0]
        assert path[0] == pytest.approx(cox_deviance(y[300:400], linear[300:400]))


@pytest.mark.parametrize("family, q", [("repleaf", START), ("two_heads", TWO)])
def test_without_trees_the_refit_is_the_linear_model_on_all_rows(monkeypatch, family, q):
    X, cat, y = table(4, 420)
    monkeypatch.setattr(M, "pooled_rounds", lambda paths: 0)
    raw, info = M.fit_refit(dict(member=[family, q]), X, cat, y, ntr, nva, 2)
    ridge = M.fit_ridge(dict(all=True), X, cat, y, ntr, nva, 2)[0]
    one = raw if raw.ndim == 1 else raw[:, 0]
    np.testing.assert_allclose(one, ridge - ridge[:ntr + nva].mean(), atol=1e-12)
    a, b = M.run("refit", dict(member=[family, q]), X, cat, y, ntr, nva, 2), M.run("ridge", dict(all=True), X, cat, y, ntr, nva, 2)
    assert a["ibs"] == pytest.approx(b["ibs"], abs=2e-4) and a["c"] == pytest.approx(b["c"], abs=2e-3)


def test_test_rows_get_the_scores_of_a_model_trained_on_all_known_rows():
    X, cat, y = table(5, 500)
    n = ntr + nva
    raw, info = M.fit_refit(dict(member=["repleaf", START], rule="mean"), X, cat, y, ntr, nva, 3)
    offset = M.crossfit_ridge(X, cat, y, n, 3)[0]
    F, objective = M.frame(X, cat), M.Offset(M.CoxMM(), {n: offset[:n]})
    est = M.Censored(objective=objective, eval_metric="cox_deviance", n_estimators=info["rounds"], random_state=3, **M.TREE)
    with M.plugged(True, 0):
        est.fit(F.iloc[:n], y[:n])
    want = est._predict_raw(F) + offset
    np.testing.assert_allclose(raw[n:], (want - want[:n].mean())[n:], atol=1e-12)


def test_test_rows_do_not_change_the_fit():
    X, cat, y = table(6, 460)
    n, other, times = ntr + nva, X.copy(), np.full(460, -7.0)
    other[n:, :4] += 100
    times[:n] = y[:n]
    for p in (dict(member=["repleaf", START]), dict(member=["two_heads", TWO])):
        a, b = M.fit_refit(p, X, cat, y, ntr, nva, 0), M.fit_refit(p, other, cat, times, ntr, nva, 0)
        assert a[1]["rounds"] == b[1]["rounds"]
        np.testing.assert_allclose(a[0][:n], b[0][:n], atol=1e-12)


def test_all_curves_of_the_two_scores_share_one_baseline():
    X, cat, y = table(8, 460)
    n, at = ntr + nva, np.quantile(np.abs(y), [0.2, 0.5, 0.8])
    raw, info = M.fit_refit(dict(member=["two_heads", TWO], rule="mean"), X, cat, y, ntr, nva, 1)
    assert info["rounds"] > 0 and np.ptp(raw[:, 1]) > 0
    clock = M.TwoHeads(0.5)
    clock.init_score(y[:n])
    np.testing.assert_allclose(info["curves"](np.arange(len(y)), at), M.two_head_curves(y[:n], raw[:n], raw, clock, at))


def test_the_repair_of_two_scores_is_no_worse_than_that_of_one_when_nothing_changes_with_time():
    """As first written, every quarter had a baseline of its own and the slope of the repair fell to 0.6."""
    slopes = []
    for seed in range(6):
        r = np.random.default_rng(seed)
        X = r.normal(size=(500, 8))
        f = X @ np.array([0.5, -0.4, 0.3, 0.2, 0, 0, 0, 0])
        t, c = (r.exponential(1, 500) * np.exp(-f)) ** (1 / 1.2) * 10, r.exponential(20, 500)
        y = np.where(t <= c, np.maximum(t, 1e-3), -np.maximum(c, 1e-3))
        slopes.append(M.run("refit", dict(member=["two_heads", TWO]), X, [0] * 8, y, 225, 75, seed)["slope"])
    assert np.mean(slopes) > 0.85, slopes


def test_every_arm_runs_and_every_comparison_of_the_verdict_exists():
    arms = importlib.import_module("arms_sv3").ARMS
    names = [a[0] for a in arms]
    assert len(set(names)) == len(names) and {n for pair in V.PAIRS for n in pair} == set(names)
    X, cat, y = table(1, 420)
    for name, family, p in arms:
        out = M.run(family, p, X, cat, y, ntr, nva, 0)
        assert np.isfinite([out["c"], out["ibs"], out["nll"], out["rounds"]]).all() and out["c"] > 0.6, name


def made_up(effect, tables=30, seed=0):
    """Records in which every arm has the given effects (dI in %, dC in points) on top of noise."""
    import pandas as pd

    r, rows = np.random.default_rng(seed), []
    for t in range(tables):
        for arm in sorted({n for pair in V.PAIRS for n in pair}):  # always in the same order, or the noise differs from run to run
            i, c = effect.get(arm, (0, 0))
            rows.append(dict(table=f"t{t}", seed=10, arm=arm, fold=0, failed=False, events=100 if t < 13 else 1000, ibs=0.15 * np.exp((i + 0.1 * r.normal()) / 100), ibs_km=0.2,
                             c=0.7 + (c + 0.05 * r.normal()) / 100, nll=1.0, uno=0.7))
    return pd.DataFrame(rows)


GAIN = (-0.7, 0.4)
GOOD = dict(start_rotate=GAIN, cv_refit=GAIN, cv_refit_mean=GAIN, cv_refit_placebo=GAIN, cv_refit_four=GAIN, refit=(-0.3, 0.2), cv_leaves4=GAIN, cv_two_heads=GAIN)


@pytest.mark.parametrize("change, first", [
    ({}, "1: one model on all rows; the library"),
    (dict(refit=GAIN), "1: one model on all rows; no new code"),
    (dict(refit=(-0.57, 0.4), start_rotate=(-0.83, 0.4)), "1: one model on all rows; the library"),  # near its neighbour, but not near the best
    (dict(start_rotate=(-1.5, 0.9)), "2a: averaging is part of the gain; the library gets the mean"),
    (dict(start_rotate=(-1.2, 0.7), cv_refit_four=(-1.6, 1.0)), "2a: averaging is part of the gain; four models"),
    (dict(cv_refit=(0, 0)), "3: the library gets the mean"),
    (dict(cv_refit=(0, 0), start_rotate=(0, 0)), "3: sv2 is not confirmed"),
    (dict(ridge_all=GAIN), "7: "),
    (dict(cv_refit_placebo=(-1.4, 0.8)), "1: one model"),  # the better draw does not hurt
    (dict(cv_refit=(0, 0), cv_refit_placebo=(-1.4, 0.8)), "3: "),  # the worse one counts
])
def test_the_verdict_takes_the_branch_that_was_written_down(change, first):
    said = V.decide(V.read(made_up({**GOOD, **change})))[0]
    assert said.startswith(first), said


def test_two_equal_methods_whose_difference_is_noisy_end_undecided_not_as_a_gain_from_averaging():
    import pandas as pd

    d = made_up(GOOD)
    r = np.random.default_rng(1)
    noise = pd.Series(r.normal(size=30) * 0.9, index=[f"t{i}" for i in range(30)])
    noise -= noise.mean() - 0.05
    rows = d.arm.isin(["start_rotate"])
    d.loc[rows, "ibs"] *= np.exp(-d.table[rows].map(noise) / 100)
    said = V.decide(V.read(d))[0]
    assert said.startswith("2b: undecided"), said


def test_the_other_branches():
    said = V.decide(V.read(made_up({**GOOD, "cv_two_heads": (-1.2, 0.6), "cv_leaves4": (-1.2, 0.6)})))
    assert "goes on" in said[1] and "4 leaves become" in said[2] and "does not pass" in said[3]
    said = V.decide(V.read(made_up({**GOOD, "cv_refit_placebo": (-1.4, 0.8), "cv_two_heads": (-1.2, 0.6)})))
    assert "given up" in said[1] and "8 leaves" in said[2] and "both draws" in said[3]
