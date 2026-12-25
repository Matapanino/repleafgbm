"""Censored targets: Cox partial likelihood, concordance, and what they feed."""

from __future__ import annotations

import numpy as np
import pytest

from repleafgbm.core.leaf_models import ConstantLeafModel
from repleafgbm.core.survival import (
    CoxPH,
    concordance_index,
    cox_deviance,
    encode_survival_target,
    log_baseline_hazard,
)


def _data(seed: int, n: int = 40, ties: bool = True):
    rng = np.random.default_rng(seed)
    time = rng.integers(1, 9, n).astype(float) if ties else rng.permutation(n) + 1.0
    event = rng.random(n) < 0.6
    event[0] = True
    return encode_survival_target(event, time), rng.normal(size=n), rng.uniform(0.2, 3.0, n)


def _efron_loss(y, f, w):
    """Negative log partial likelihood, written out event time by event time."""
    time, event = np.abs(y), (y > 0) & (w > 0)
    loss = 0.0
    for t in np.unique(time[event]):
        tied = event & (time == t)
        d = int(tied.sum())
        risk = (w * np.exp(f))[time >= t].sum()
        tied_risk = (w * np.exp(f))[tied].sum()
        loss -= (w * f)[tied].sum()
        for k in range(d):
            loss += w[tied].mean() * np.log(risk - k / d * tied_risk)
    return loss


@pytest.mark.parametrize("ties", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_cox_gradient_matches_finite_differences_and_the_hessian_bounds_them(ties, weighted):
    y, f, w = _data(3, ties=ties)
    if weighted:
        w[[4, 9]] = 0.0
    else:
        w = np.ones_like(w)
    grad, hess = CoxPH().weighted_grad_hess(y, f, w if weighted else None)
    eps = 1e-4
    for i in range(len(y)):
        up, down = f.copy(), f.copy()
        up[i] += eps
        down[i] -= eps
        values = [_efron_loss(y, v, w) for v in (up, f, down)]
        assert grad[i] == pytest.approx((values[0] - values[2]) / (2 * eps), abs=1e-6)
        assert hess[i] >= (values[0] - 2 * values[1] + values[2]) / eps**2 - 1e-4
    np.testing.assert_allclose(hess, grad + w * (y > 0), atol=1e-12)  # expected events


@pytest.mark.parametrize("seed", range(5))
def test_a_leaf_never_raises_the_loss(seed):
    """Whatever the groups of rows and the scores: the step minimizes an upper bound."""
    y, f, w = _data(seed, n=60)
    f = 4 * f
    leaves = np.array_split(np.random.default_rng(seed).permutation(len(y)), 6)
    model = ConstantLeafModel(l2=0.0)
    model.log_steps = True
    for _ in range(4):
        grad, hess = CoxPH().weighted_grad_hess(y, f, w)
        step = model.fit_leaves(leaves, grad, hess).bias
        after = f.copy()
        for rows, value in zip(leaves, step):
            after[rows] += value
            observed, expected = w[rows][y[rows] > 0].sum(), hess[rows].sum()
            if observed > 0:
                assert value == pytest.approx(np.log(observed / expected))
        assert _efron_loss(y, after, w) <= _efron_loss(y, f, w) + 1e-9
        f = after


def test_cox_ignores_shifts_row_order_and_time_units():
    y, f, w = _data(5)
    grad, hess = CoxPH().weighted_grad_hess(y, f, w)
    order = np.random.default_rng(0).permutation(len(y))
    for yy, ff, back in (
        (y, f + 700.0, slice(None)),
        (np.sign(y) * np.abs(y) ** 3, f, slice(None)),
    ):
        g, h = CoxPH().weighted_grad_hess(yy, ff, w)
        np.testing.assert_allclose(g[back], grad, atol=1e-10)
        np.testing.assert_allclose(h[back], hess, atol=1e-10)
    g, h = CoxPH().weighted_grad_hess(y[order], f[order], w[order])
    np.testing.assert_allclose(g, grad[order], atol=1e-10)
    np.testing.assert_allclose(h, hess[order], atol=1e-10)


def test_cox_gradients_sum_to_zero_and_are_finite_at_extreme_scores():
    y, f, w = _data(6)
    grad, _ = CoxPH().weighted_grad_hess(y, f, w)
    assert grad.sum() == pytest.approx(0.0, abs=1e-9)
    for scale in (1e2, 1e4):
        grad, hess = CoxPH().weighted_grad_hess(y, f * scale, w)
        assert np.isfinite(grad).all() and np.isfinite(hess).all() and (hess >= 0).all()


def test_cox_row_with_weight_zero_is_absent():
    y, f, w = _data(7)
    w[[2, 5, 11]] = 0.0
    keep = w > 0
    grad, hess = CoxPH().weighted_grad_hess(y, f, w)
    g, h = CoxPH().weighted_grad_hess(y[keep], f[keep], w[keep])
    np.testing.assert_allclose(grad[keep], g, atol=1e-12)
    np.testing.assert_allclose(hess[keep], h, atol=1e-12)
    assert (grad[~keep] == 0).all()


def test_censored_at_an_event_time_is_still_at_risk():
    y = encode_survival_target([True, False], [2.0, 2.0])
    grad, _ = CoxPH().weighted_grad_hess(y, np.zeros(2), None)
    np.testing.assert_allclose(grad, [-0.5, 0.5])


def test_cox_deviance_equals_the_written_out_loss():
    y, f, w = _data(8)
    events = w[y > 0].sum()
    assert cox_deviance(y, f, w) == pytest.approx(_efron_loss(y, f, w) / events)


def _pairs(y, score, w):
    time, event = np.abs(y), y > 0
    num = den = 0.0
    for i in range(len(y)):
        for j in range(len(y)):
            if event[i] and (time[i] < time[j] or (time[i] == time[j] and not event[j])):
                den += w[i] * w[j]
                num += w[i] * w[j] * ((score[i] > score[j]) + 0.5 * (score[i] == score[j]))
    return num / den


@pytest.mark.parametrize("seed", range(4))
def test_concordance_matches_counting_every_pair(seed):
    y, f, w = _data(seed, n=70)
    score = np.round(f, 1)
    assert concordance_index(y, score) == pytest.approx(_pairs(y, score, np.ones(len(y))))
    assert concordance_index(y, score, w) == pytest.approx(_pairs(y, score, w))
    assert concordance_index(y, -score) == pytest.approx(1 - concordance_index(y, score))


def test_concordance_needs_a_comparable_pair():
    with pytest.raises(ValueError, match="comparable"):
        concordance_index(encode_survival_target([False, False], [1.0, 2.0]), np.zeros(2))


@pytest.mark.parametrize("ties", [True, False])
def test_baseline_hazard_matches_direct_sums(ties):
    y, f, w = _data(9, ties=ties)
    w[[3, 8]] = 0.0
    time, event = np.abs(y), (y > 0) & (w > 0)
    times, total, want = np.unique(time[event]), 0.0, []
    for t in times:
        tied = event & (time == t)
        d, risk = int(tied.sum()), (w * np.exp(f))[time >= t].sum()
        tied_risk = (w * np.exp(f))[tied].sum()
        total += sum(w[tied].mean() / (risk - k / d * tied_risk) for k in range(d))
        want.append(total)
    at, log_h = log_baseline_hazard(y, f, w)
    np.testing.assert_array_equal(at, times)
    np.testing.assert_allclose(np.exp(log_h), want, rtol=1e-12)


def test_baseline_hazard_without_scores_is_the_tie_corrected_nelson_aalen():
    y = encode_survival_target([True, True, False, True], [1.0, 1.0, 2.0, 3.0])
    times, hazard = log_baseline_hazard(y, np.zeros(4))
    hazard = np.exp(hazard)
    np.testing.assert_allclose(times, [1.0, 3.0])
    np.testing.assert_allclose(hazard, [1 / 4 + 1 / 3, 1 / 4 + 1 / 3 + 1])


@pytest.mark.parametrize(
    "event, time, message",
    [
        ([True, False], [1.0, 0.0], "positive"),
        ([True, False], [1.0, -2.0], "positive"),
        ([True, False], [1.0, np.nan], "finite"),
        ([True, False], [1.0, np.inf], "finite"),
        ([1, 2], [1.0, 2.0], "event"),
        ([0.5, 1.0], [1.0, 2.0], "event"),
        ([True], [1.0, 2.0], "same length"),
    ],
)
def test_bad_targets_are_refused(event, time, message):
    with pytest.raises(ValueError, match=message):
        encode_survival_target(event, time)


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_targets_that_hide_an_event_are_refused(bad):
    """An event at time 0 has no sign, so it would silently count as censored."""
    y = np.array([bad, 5.0, -7.0])
    for use in (
        lambda: CoxPH().init_score(y),
        lambda: cox_deviance(y, np.zeros(3)),
        lambda: concordance_index(y, np.zeros(3)),
        lambda: log_baseline_hazard(y, np.zeros(3)),
    ):
        with pytest.raises(ValueError, match="non-zero"):
            use()


def test_undefined_scores_are_refused_by_the_metrics():
    y, score = np.array([1.0, 5.0, -7.0]), np.array([0.0, np.nan, 1.0])
    for metric in (cox_deviance, concordance_index):
        with pytest.raises(ValueError, match="finite"):
            metric(y, score)


def test_deviance_is_exact_for_scores_far_apart():
    y = np.array([1.0, 2.0])
    assert cox_deviance(y, np.array([0.0, -1000.0])) == pytest.approx(0.0, abs=1e-12)
    assert cox_deviance(y, np.array([-1000.0, 0.0])) == pytest.approx(500.0)
    # two tied events, 2000 apart: log(1 + e^-2000) + log((1 + e^-2000) / 2) + 2000
    tied = cox_deviance(np.array([1.0, 1.0]), np.array([0.0, -2000.0]))
    assert tied == pytest.approx((2000.0 - np.log(2.0)) / 2)


def test_rows_outside_every_risk_set_do_not_divide_by_zero():
    """Rows censored before the first event have no gradient; a leaf of them stays finite."""
    grad, hess = CoxPH().grad_hess(np.array([-1.0, -2.0, 3.0, -4.0]), np.zeros(4))
    assert (grad[:2] == 0).all() and (hess > 0).all()
    assert -grad[:2].sum() / hess[:2].sum() == 0.0


def test_cox_is_exact_when_one_row_towers_over_all_others():
    """After it has left, the others are compared with each other, however far below."""
    y, raw = np.array([1.0, 2.0, 3.0]), np.array([400.0, 50.0, 0.0])
    grad, hess = CoxPH().weighted_grad_hess(y, raw, None)
    # Next to nothing is left to learn: the third row dies before the second with chance e^-50.
    np.testing.assert_allclose(grad, 0, atol=1e-12)
    np.testing.assert_allclose(hess, 1, atol=1e-12)
    times, log_hazard = log_baseline_hazard(y, raw)
    np.testing.assert_array_equal(times, y)
    np.testing.assert_allclose(log_hazard, [-400.0, -50.0, np.log1p(np.exp(-50.0))], rtol=1e-12)
    far = CoxPH().weighted_grad_hess(y, raw * 1e4, None)
    assert np.isfinite(far).all()


def test_the_scale_of_the_weights_only_scales_the_loss():
    y, f, _ = _data(9)
    grad, hess = CoxPH().weighted_grad_hess(y, f, None)
    for c in (1e-9, 1e9):
        g, h = CoxPH().weighted_grad_hess(y, f, np.full(len(y), c))
        np.testing.assert_allclose(g / c, grad, atol=1e-10)
        np.testing.assert_allclose(h / c, hess, atol=1e-10)


def test_concordance_refuses_unequal_lengths():
    with pytest.raises(ValueError, match="length"):
        concordance_index(np.array([1.0, 2.0, 3.0]), np.zeros(4))
    with pytest.raises(ValueError, match="length"):
        concordance_index(np.array([1.0, 2.0, 3.0]), np.zeros(3), np.ones(5))


def test_a_heavy_row_leaves_the_hessians_of_the_others_alone():
    y, w = np.array([-1.0, 2.0, 3.0]), np.array([1e18, 1.0, 1.0])
    g, h = CoxPH().weighted_grad_hess(y, np.zeros(3), w)
    np.testing.assert_allclose(g, [0, -0.5, 0.5])
    np.testing.assert_allclose(h[1:], [0.5, 1.5])
    _, h = CoxPH().weighted_grad_hess(y, np.zeros(3), np.array([0.0, 1.0, 1.0]))
    assert 0 < h[0] < 1e-9


def test_the_unit_of_the_weights_does_not_choose_the_leaves():
    from repleafgbm import RepLeafSurvival

    # Every row in every tree: in a gap of the sampled rows all cuts are equally good, and
    # rounding would choose between them.
    kw = dict(leaf_model="adaptive", n_estimators=60, num_leaves=6, min_samples_leaf=20)
    kw["subsample"] = 1.0
    for seed, unit in ((0, 1 / 64), (2, 64.0)):  # powers of two, so that nothing is rounded
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(400, 3))
        y = np.ceil(20 * rng.exponential(size=400) * np.exp(-0.25 * X[:, 0]))
        plain = RepLeafSurvival(l2_leaf=1.0, **kw).fit(X, y).predict(X)
        same = RepLeafSurvival(l2_leaf=unit, **kw).fit(X, y, sample_weight=np.full(400, unit))
        np.testing.assert_allclose(same.predict(X), plain, atol=1e-9)
