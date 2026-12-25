"""What two independent readers found in sv1 and sv2 before they were sent."""
import importlib

import candidates as C
import models as M
import numpy as np
import pytest
import theories as T
from repleafgbm.core.survival import cox_deviance
from smoke import table


def test_cox_cut_into_slices_is_cox_when_nothing_changes_with_time():
    X, cat, y = table(5, 300)
    y = np.sign(y) * np.ceil(np.abs(y) * 4) / 4  # ties, also at the cuts
    f = np.nan_to_num(X[:, 0])
    edges = np.quantile(y[y > 0], [0.3, 0.6], method="lower")
    person, k, end = M.cut_rows(y, edges)
    assert len(person) > len(y) and (end > 0).sum() == (y > 0).sum()
    loss = C.SlicedCox({len(end): (k, 0.4 * f[person])})
    g, h = loss.grad_hess(end, 0.6 * f[person])
    whole_g, whole_h = C.CoxMM().grad_hess(y, f)
    np.testing.assert_allclose(np.bincount(person, g), whole_g, atol=1e-10)
    np.testing.assert_allclose(np.bincount(person, h), whole_h, atol=1e-10)
    assert loss.loss(end, 0.6 * f[person]) == pytest.approx(cox_deviance(y, f), abs=1e-10)


def test_the_gradient_of_the_sliced_loss_is_its_slope():
    X, cat, y = table(6, 80)
    person, k, end = M.cut_rows(y, np.quantile(y[y > 0], [0.5]))
    loss = C.SlicedCox({len(end): (k, np.zeros(len(end)))})
    raw = np.random.default_rng(0).normal(size=len(end))
    g = loss.grad_hess(end, raw)[0]
    for i in (0, 7, len(end) - 1):
        d = np.zeros(len(end)); d[i] = 1e-5
        assert (loss.loss(end, raw + d) - loss.loss(end, raw - d)) / 2e-5 * (y > 0).sum() == pytest.approx(g[i], abs=1e-6)


def test_the_hazard_model_with_one_slice_gives_the_curves_of_cox():
    X, cat, y = table(2, 400)
    raw, info = M.fit_hazard(dict(slices=1), X, cat, y, 240, 80, 0)
    at = np.quantile(y[y > 0], [0.2, 0.5, 0.8])
    from scoring import breslow_curves

    np.testing.assert_allclose(info["curves"](np.arange(400), at), breslow_curves(y[:240], raw[:240, 0], raw[:, 0], at), rtol=1e-9)


def test_both_two_headed_ideas_of_sv1_keep_one_tree_a_round():
    arms = {a[0]: a[2] for a in importlib.import_module("arms_sv1").ARMS}
    X, cat, y = table(3, 300)
    for name in ("two_heads", "cure"):
        _, info = M.fit_two_heads(dict(arms[name]), X, cat, y, 180, 60, 0)
        assert 0 <= info["second"] <= 1
    leaf = T.OneHead(1.0, (1,), (1.0, 1.0))
    assert leaf.columns == (1,)


def test_the_rival_gets_its_sigma_from_the_validation_rows_as_our_own_model_does(monkeypatch):
    pytest.importorskip("xgboost")
    X, cat, y = table(4, 300)
    seen = []
    scale = C.AFT.scale
    monkeypatch.setattr(C.AFT, "scale", lambda self, a, b: seen.append(len(a)) or scale(self, a, b))
    M.fit_xgboost(dict(objective="survival:aft", min_child_weight=5, aft_loss_distribution="normal", aft_loss_distribution_scale=1.0), X, cat, y, 180, 60, 0)
    assert seen[-1] == 60


def test_a_rotated_model_learns_from_every_event_and_scores_known_rows_unseen():
    X, cat, y = table(7, 400)
    ntr, nva = 240, 80
    calls = []

    def spy(p, X, cat, y, ntr, nva, seed):
        calls.append((ntr, nva, X[:ntr, 0].copy()))
        return np.where(np.arange(len(y)) < ntr, 1000.0, 0.0) + X[:, 1], dict(rounds=5, valid=0.5)

    M.MODELS["spy"] = spy
    try:
        Z = np.column_stack([np.arange(400.0), np.zeros(400)])
        raw, info = M.fit_rotate(dict(member=["spy", {}]), Z, [0, 0], y, ntr, nva, 0)
    finally:
        del M.MODELS["spy"]
    assert len(calls) == 4 and all(a + b == ntr + nva for a, b, _ in calls)
    used = np.bincount(np.concatenate([c[2] for c in calls]).astype(int), minlength=400)
    assert (used[:320] == 3).all() and (used[320:] == 0).all()  # test rows are never trained on
    assert np.ptp(raw) < 10  # a known row is scored by the model that did not learn from it: no 1000 anywhere (parts differ by a row or two)


def test_curves_of_different_kinds_can_be_mixed_without_a_theory():
    arms = {a[0]: a for a in importlib.import_module("arms_sv2").ARMS}
    assert {"start_rotate", "ridge_rotate", "other_five"} <= set(arms)
    kinds = [m[0] for m in arms["other_five"][2]["members"]]
    assert len(kinds) == len(arms["theories"][2]["members"]) and "hazard" not in kinds


def test_the_reading_asks_for_more_than_the_linear_model():
    import verdict_sv1 as V

    assert "ridge" in V.SECOND["start"] and "ridge" in V.SECOND["blend"] and V.SECOND["start_rotate"] == ["start", "same_five", "ridge_rotate"]
