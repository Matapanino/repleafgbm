import numpy as np
import pytest
from candidates import AFT, CoxMM, LogLeaf, TwoHeads

from repleafgbm.core.survival import CoxPH, cox_deviance


def data(seed=0, n=60, ties=True):
    r = np.random.default_rng(seed)
    t = r.integers(1, 12, n) + 0.0 if ties else r.exponential(size=n) + 0.01
    e = r.random(n) < 0.6
    return np.where(e, t, -t), r


def test_the_bound_of_cox_has_the_same_gradient_and_never_less_curvature():
    y, r = data()
    f = r.normal(size=60)
    g, h = CoxPH().grad_hess(y, f)
    g2, h2 = CoxMM().grad_hess(y, f)
    np.testing.assert_allclose(g, g2, atol=1e-12)
    assert (h2 >= h - 1e-12).all()


@pytest.mark.parametrize("seed", range(5))
def test_exact_leaf_values_always_lower_the_partial_likelihood_loss(seed):
    y, r = data(seed)
    f, leaves = r.normal(size=60) * 2, r.integers(0, 6, 60)
    g, h = CoxMM().grad_hess(y, f)
    v = LogLeaf(l2=0.5).fit_leaves([np.flatnonzero(leaves == k) for k in range(6)], g, h).bias
    before = cox_deviance(y, f)
    for rate in (0.1, 0.5, 1.0):
        after = cox_deviance(y, f + rate * v[leaves])
        assert after < before + 1e-12


def test_at_equal_scores_full_event_weights_count_the_pairs_of_harrells_c():
    y, r = data(ties=False)
    n = len(y)
    g, _ = CoxMM(power=1.0).grad_hess(y, np.zeros(n))
    t, e = np.abs(y), y > 0
    earlier = np.array([(e & (t <= t[i])).sum() for i in range(n)])
    at_risk = np.array([(t >= t[i]).sum() for i in range(n)])
    np.testing.assert_allclose(n * g, earlier - e * at_risk, atol=1e-9)


@pytest.mark.parametrize("noise", ["normal", "logistic", "extreme"])
def test_aft_derivatives_and_scale(noise):
    y, r = data(1)
    f, m = r.normal(size=60) + 1.5, AFT(noise)
    s = m.scale(y, f)
    g, h = m.grad_hess(y, f)
    for i in range(0, 60, 7):
        d = np.zeros(60); d[i] = 1e-4
        up, mid, down = (m.loss(y, f + k * d, s) for k in (1, 0, -1))
        assert g[i] == pytest.approx(s**2 * (up - down) / 2e-4, abs=1e-5)
        assert h[i] == pytest.approx(s**2 * (up - 2 * mid + down) / 1e-8, abs=1e-3)
    assert m.loss(y, f, s) <= min(m.loss(y, f, s * k) for k in (0.98, 1.02)) + 1e-12


def test_aft_start_is_the_best_constant():
    y, _ = data(2)
    m = AFT("normal")
    f = m.init_score(y)
    best = m.loss(y, np.full(60, f), m.scale(y, np.full(60, f)))
    for k in (-0.05, 0.05):
        raw = np.full(60, f + k)
        assert best < m.loss(y, raw, m.scale(y, raw))


def test_two_heads_derivatives_and_the_cox_special_case():
    y, r = data(3)
    raw, m = r.normal(size=(60, 2)), TwoHeads(0.7, 8)
    g, h = m.grad_hess(y, raw)
    for i in range(0, 60, 9):
        for k in (0, 1):
            d = np.zeros((60, 2)); d[i, k] = 1e-5
            assert g[i, k] == pytest.approx((m.loss(y, raw + d) - m.loss(y, raw - d)) / 2e-5, abs=1e-5)
    y, r = data(4, ties=False)
    raw = r.normal(size=(60, 2))
    np.testing.assert_allclose(TwoHeads(0.0).grad_hess(y, raw)[0][:, 0], CoxPH().grad_hess(y, raw[:, 0])[0], atol=1e-10)


def _frailty_data(theta, n=4000, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    factor = r.gamma(1 / theta, theta, n) if theta else np.ones(n)
    t = r.exponential(size=n) / (factor * np.exp(x))
    c = r.exponential(3, n)
    return x, np.where(t <= c, t, -c)


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_the_size_of_unseen_differences_is_recovered_at_the_true_scores(theta):
    from candidates import Frailty

    x, y = _frailty_data(theta)
    m = Frailty()
    m.grad_hess(y, x)
    assert m.theta == theta


def test_frailty_gradient_is_the_slope_of_its_likelihood_and_zero_is_cox():
    from candidates import Frailty

    y, r = data(5, ties=False)
    f = r.normal(size=60)
    m = Frailty(0.8)
    g, _ = m.grad_hess(y, f)
    for i in range(0, 60, 11):
        d = np.zeros(60)
        d[i] = 1e-4
        up, down = (m.hazard(y, f + k * d, 0.8, steps=3000)[2] for k in (1, -1))
        assert g[i] == pytest.approx(-(up - down) / 2e-4, abs=2e-2)
    np.testing.assert_allclose(Frailty(0.0).grad_hess(y, f)[0], CoxPH().grad_hess(y, f)[0], atol=1e-9)


def test_cure_gradient_is_the_slope_of_its_likelihood():
    from candidates import Cure

    y, r = data(6, ties=False)
    raw, m = r.normal(size=(60, 2)), Cure()
    g, _ = m.grad_hess(y, raw)
    for i in range(0, 60, 11):
        for k in (0, 1):
            d = np.zeros((60, 2))
            d[i, k] = 1e-4
            slope = -(m.latent(y, raw + d, 3000)[3] - m.latent(y, raw - d, 3000)[3]) / 2e-4
            assert g[i, k] == pytest.approx(slope, abs=2e-2)


def test_expected_rank_agrees_with_the_order_of_one_dimensional_scores():
    from candidates import expected_rank

    f, base = np.linspace(-2, 2, 30), np.linspace(0.05, 2, 25)
    c = np.exp(-base[None, :] * np.exp(f)[:, None])
    assert (np.diff(expected_rank(c, base, c.mean(0))) > 0).all()


def test_two_head_curves_fall_and_equal_cox_without_the_second_head():
    from candidates import two_head_curves

    from repleafgbm.core.survival import log_baseline_hazard

    y, r = data(7, ties=False)
    raw, at = r.normal(size=(60, 2)), np.quantile(np.abs(y), np.linspace(0.1, 0.9, 7))
    c = two_head_curves(y, raw, raw, TwoHeads(0.8, 8), at)
    assert (np.diff(c, axis=1) <= 1e-12).all()
    t, h = log_baseline_hazard(y, raw[:, 0])
    cox = np.exp(-np.r_[0.0, np.exp(h)][np.searchsorted(t, at, side="right")][None, :] * np.exp(raw[:, 0])[:, None])
    np.testing.assert_allclose(two_head_curves(y, raw, raw, TwoHeads(0.0), at), cox, atol=1e-10)


def test_the_second_head_gets_newton_steps_and_the_first_exact_ones():
    rows, g, h = [np.arange(4)], np.full((4, 2), 0.75), np.full((4, 2), 0.25)
    first, second = LogLeaf(l2=1.0).fit_leaves_multiclass([rows, rows], g, h, None)
    assert first.bias[0] < -1.5 and second.bias[0] == pytest.approx(-1.5)


def test_the_clock_of_two_heads_is_learned_once():
    m, y = TwoHeads(0.5, 16), np.arange(1.0, 101.0)
    m.init_score(y)
    train = m.prepare(y)[3]
    late = m.prepare(y[50:])
    np.testing.assert_array_equal(late[3], train[50:])
    assert late[3][0] == 8
