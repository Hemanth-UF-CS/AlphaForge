import cvxpy as cp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats as sps
from sklearn.covariance import LedoitWolf

from alphaforge.finance import covariance, portfolio, risk
from alphaforge.finance import market_making as mm


def random_cov(n, seed, k=3):
    rng = np.random.default_rng(seed)
    b = rng.normal(0, 1, (n, k))
    return b @ b.T + np.diag(rng.uniform(0.5, 2, n))


# ---- market making


def test_exact_solution_satisfies_the_hjb():
    """Differentiate v numerically and put it back in the equation, and check that the closed-form
    quotes are the argmax of the Hamiltonian."""
    g, m = 0.1, mm.Market()
    e = mm.Exact(g, m, cap=12)
    h = 1e-5
    for tau in (0.2, 0.9):
        dv = (e.v(tau + h) - e.v(tau - h)) / (2 * h)
        np.testing.assert_allclose(dv, -e.matrix @ e.v(tau), rtol=1e-6)
        v = e.v(tau)
        bid, _ = e.quotes(tau)
        for i in (5, 12, 18):
            # Buying one unit at s - d multiplies the value by exp(-gamma d) (v_q+1/v_q)^(-gamma/k).
            d = np.linspace(bid[i] - 1, bid[i] + 1, 4001)
            ratio = np.exp(-g * d) * (v[i + 1] / v[i]) ** (-g / m.k)
            value = m.a * np.exp(-m.k * d) * (1 - ratio)
            assert abs(d[value.argmax()] - bid[i]) < 1e-3


def test_exact_quotes_are_symmetric_and_skewed():
    bid, ask = mm.Exact(0.1, mm.Market(), cap=10).quotes(0.5)
    np.testing.assert_allclose(bid, ask[::-1])
    assert (np.diff(bid[:-1]) > 0).all()  # the longer we are, the lower we bid


def test_first_order_formula_limits():
    m = mm.Market()
    b, a = mm.as_quotes(0, 0.0, 0.1, m)
    assert a == b == pytest.approx(np.log1p(0.1 / 1.5) / 0.1)
    # As gamma -> 0 the half-spread tends to the risk-neutral 1/k.
    assert mm.optimal_spread(1e-8, 2, 1.5, 1.0) / 2 == pytest.approx(1 / 1.5, rel=1e-6)
    assert mm.reservation(100, 3, 0.1, 2, 0.5) == pytest.approx(100 - 3 * 0.1 * 4 * 0.5)


def test_inventory_control_reduces_risk():
    m = mm.Market()
    s = mm.strategies(0.1, m, 200)
    r = {k: mm.simulate(m, f, 4000, 200, seed=3, cap=30) for k, f in s.items()}
    assert r["avellaneda-stoikov"]["pnl"].std() < 0.7 * r["symmetric"]["pnl"].std()
    assert abs(r["avellaneda-stoikov"]["q"]).mean() < 0.6 * abs(r["symmetric"]["q"]).mean()
    ce = {k: mm.certainty_equivalent(v["pnl"], 0.1) for k, v in r.items()}
    assert ce["exact"] > ce["symmetric"]
    assert ce["exact"] > ce["avellaneda-stoikov"] - 0.5


def test_certainty_equivalent_of_gaussian():
    x = np.random.default_rng(0).normal(5, 2, 400_000)
    assert mm.certainty_equivalent(x, 0.3) == pytest.approx(5 - 0.3 * 4 / 2, abs=0.02)


# ---- covariance


@pytest.mark.parametrize("n,p", [(60, 20), (500, 12), (30, 40)])
def test_ledoit_wolf_matches_sklearn(n, p):
    x = np.random.default_rng(n).multivariate_normal(np.zeros(p), random_cov(p, 1), n)
    got, rho = covariance.ledoit_wolf(x)
    ref = LedoitWolf().fit(x)
    np.testing.assert_allclose(got, ref.covariance_, rtol=1e-8)
    assert rho == pytest.approx(ref.shrinkage_, rel=1e-8)


def test_shrinkage_beats_sample_when_data_is_short():
    cov = random_cov(30, 5)
    rng = np.random.default_rng(6)
    loss = {k: 0.0 for k in covariance.ESTIMATORS}
    for _ in range(30):
        x = rng.multivariate_normal(np.zeros(30), cov, 45)
        for k, f in covariance.ESTIMATORS.items():
            loss[k] += ((f(x) - cov) ** 2).sum()
    assert loss["ledoit-wolf"] < loss["sample"]
    assert loss["eigenvalue clipping"] < loss["sample"]


def test_estimators_are_positive_definite():
    x = np.random.default_rng(7).normal(size=(25, 20))
    for k, f in covariance.ESTIMATORS.items():
        c = f(x)
        np.testing.assert_allclose(c, c.T, atol=1e-12)
        assert np.linalg.eigvalsh(c).min() > (-1e-12 if k == "sample" else 0)


def test_ewma_weights():
    x = np.random.default_rng(8).normal(size=(5000, 3))
    np.testing.assert_allclose(covariance.ewma(x, 1e9), covariance.sample(x), atol=1e-6)


# ---- portfolios


def test_closed_forms_match_solver():
    cov, mu = random_cov(8, 2), np.random.default_rng(3).normal(0, 1, 8)
    w = cp.Variable(8)
    cp.Problem(
        cp.Maximize(mu @ w - 1.5 * cp.quad_form(w, cp.psd_wrap(cov))), [cp.sum(w) == 1]
    ).solve()
    np.testing.assert_allclose(portfolio.mean_variance(mu, cov, 3.0, 1.0), w.value, atol=1e-4)
    mv = portfolio.min_variance(cov)
    for _ in range(50):
        d = np.random.default_rng(4).normal(size=8)
        d -= d.mean()
        assert (mv + 0.1 * d) @ cov @ (mv + 0.1 * d) >= mv @ cov @ mv


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from([0.0, 0.05, 0.5]))
def test_cost_aware_solvers_agree_and_satisfy_kkt(seed, cost):
    rng = np.random.default_rng(seed)
    cov, mu, w0 = random_cov(6, seed), rng.normal(0, 1, 6), rng.normal(0, 0.3, 6)
    p = portfolio.Problem(mu, cov, 2.0, w0, np.full(6, cost))
    a = portfolio.admm_l1(mu, cov, 2.0, w0, np.full(6, cost))
    assert portfolio.kkt_residual(p, a) < 1e-6
    b = p.solve()
    assert abs(p.objective(a) - p.objective(b)) < 1e-6


def test_impact_term_satisfies_kkt():
    cov, mu = random_cov(6, 1), np.linspace(-1, 1, 6)
    p = portfolio.Problem(mu, cov, 2.0, np.zeros(6), np.full(6, 0.1), np.full(6, 0.2))
    w = p.solve()
    moved = np.abs(w) > 1e-3
    g = mu - 2.0 * cov @ w
    np.testing.assert_allclose(
        g[moved], np.sign(w[moved]) * (0.1 + 0.3 * np.sqrt(np.abs(w[moved]))), atol=1e-3
    )
    assert (np.abs(g[~moved]) <= 0.1 + 1e-2).all()


def test_costs_create_a_no_trade_region():
    cov = np.eye(3)
    w0 = portfolio.mean_variance(np.array([0.1, 0.2, 0.3]), cov, 1.0)
    mu = np.array([0.1, 0.2, 0.3]) + 0.04
    w = portfolio.Problem(mu, cov, 1.0, w0, np.full(3, 0.05)).solve()
    np.testing.assert_allclose(w, w0, atol=1e-5)


def test_constraints_hold():
    cov, mu = random_cov(10, 9), np.random.default_rng(9).normal(0, 2, 10)
    p = portfolio.Problem(
        mu,
        cov,
        1.0,
        np.zeros(10),
        np.full(10, 0.01),
        max_weight=0.3,
        dollar_neutral=True,
        gross=1.5,
    )
    w = p.solve()
    assert abs(w.sum()) < 1e-6 and np.abs(w).max() < 0.3 + 1e-6 and np.abs(w).sum() < 1.5 + 1e-6


# ---- risk


def test_var_cvar_by_hand():
    pnl = -np.arange(1.0, 11.0)  # losses 1..10
    assert risk.historical_var(pnl, 0.8) == 8
    assert risk.historical_cvar(pnl, 0.8) == pytest.approx(9.5)
    # Between order statistics the 10% tail is the worst observation alone.
    assert risk.historical_cvar(pnl, 0.9) == pytest.approx(10)
    assert risk.historical_cvar(pnl, 0.95) == pytest.approx(10)


def test_gaussian_formulas_against_samples():
    x = np.random.default_rng(1).normal(0.1, 2, 1_000_000)
    for a in (0.9, 0.99):
        assert risk.gaussian_var(0.1, 2, a) == pytest.approx(risk.historical_var(x, a), rel=0.01)
        assert risk.gaussian_cvar(0.1, 2, a) == pytest.approx(risk.historical_cvar(x, a), rel=0.01)
    assert risk.cornish_fisher_var(x, 0.99) == pytest.approx(
        risk.gaussian_var(0.1, 2, 0.99), rel=0.01
    )


def test_cvar_is_coherent_where_var_is_not():
    # Two independent bonds, 4% default: VaR(95%) of each is below zero, of the pair it is not.
    rng = np.random.default_rng(2)
    a, b = (np.where(rng.random(200_000) < 0.04, -100.0, 2.0) for _ in range(2))
    assert risk.historical_var(a + b, 0.95) > risk.historical_var(a, 0.95) + risk.historical_var(
        b, 0.95
    )
    assert risk.historical_cvar(a + b, 0.95) <= risk.historical_cvar(
        a, 0.95
    ) + risk.historical_cvar(b, 0.95)


def test_min_cvar_program_agrees_with_the_estimator():
    rng = np.random.default_rng(3)
    r = rng.standard_t(4, (400, 4)) * [0.5, 1, 1.5, 2] + 0.02
    w, value = portfolio.min_cvar(r, 0.95)
    assert value == pytest.approx(risk.historical_cvar(r @ w, 0.95), abs=1e-5)
    for _ in range(30):
        v = rng.dirichlet(np.ones(4))
        assert risk.historical_cvar(r @ v, 0.95) >= value - 1e-7


def test_backtests_have_the_right_size():
    rng = np.random.default_rng(4)
    ok = [rng.random(1000) < 0.05 for _ in range(300)]
    assert np.mean([risk.kupiec(b, 0.95) < 0.05 for b in ok]) < 0.1
    assert np.mean([risk.christoffersen(b) < 0.05 for b in ok]) < 0.12
    assert risk.kupiec(rng.random(1000) < 0.1, 0.95) < 0.01
    clustered = np.repeat(rng.random(100) < 0.1, 10)
    assert risk.christoffersen(clustered) < 1e-6


def test_stress_is_conditional_expectation():
    cov = random_cov(4, 3)
    out = risk.stress(np.ones(4), cov, {"a": {0: -2.0}})
    np.testing.assert_allclose(out["a"]["shocks"], cov[:, 0] / cov[0, 0] * -2.0)
    x = np.random.default_rng(5).multivariate_normal(np.zeros(4), cov, 400_000)
    near = np.abs(x[:, 0] + 2) < 0.05
    np.testing.assert_allclose(x[near].mean(0), out["a"]["shocks"], atol=0.1)


def test_gaussian_min_cvar_equals_min_variance():
    cov = random_cov(3, 4)
    r = np.random.default_rng(6).multivariate_normal(np.zeros(3), cov, 20_000)
    w, _ = portfolio.min_cvar(r[:6000], 0.9, long_only=False)
    v = portfolio.min_variance(np.cov(r[:6000].T))
    assert sps.pearsonr(w, v).statistic > 0.95
