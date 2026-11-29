import numpy as np
import pytest
from scipy import stats as sps
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

from alphaforge.stats import linear, timeseries
from alphaforge.validation import bootstrap as bs
from alphaforge.validation import metrics, multiple


@pytest.fixture(scope="module")
def xy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 8)) @ rng.standard_normal((8, 8))
    x -= x.mean(0)
    y = x @ np.array([1, -2, 0, 0, 0.5, 0, 0, 0]) + rng.standard_normal(600)
    return x, y - y.mean()


def test_ols_is_orthogonal_and_exact(xy):
    x, y = xy
    f = linear.ols(x, y)
    np.testing.assert_allclose(np.column_stack([np.ones(600), x]).T @ f.resid, 0, atol=1e-8)
    want = np.linalg.lstsq(np.c_[np.ones(600), x], y, rcond=None)[0]
    np.testing.assert_allclose(f.beta, want, atol=1e-10)


def test_hac_widens_under_autocorrelation():
    rng = np.random.default_rng(1)
    cover = {0: 0, 40: 0}
    for _ in range(200):
        e = np.zeros(800)
        x = np.zeros(800)
        u, v = rng.standard_normal((2, 800))
        for t in range(1, 800):
            e[t], x[t] = 0.9 * e[t - 1] + u[t], 0.9 * x[t - 1] + v[t]
        for lags in cover:
            f = linear.ols(x, e, hac_lags=lags)
            cover[lags] += abs(f.t[1]) < 1.96
    # True slope zero. White errors reject far too often, Newey-West repairs most of it.
    assert cover[0] < 130 and cover[40] > 165


@pytest.mark.parametrize("lam", [0.0, 1.0, 100.0])
def test_ridge_matches_sklearn(xy, lam):
    x, y = xy
    want = Ridge(alpha=lam, fit_intercept=False, solver="cholesky").fit(x, y).coef_
    np.testing.assert_allclose(linear.ridge(x, y, lam), want, rtol=1e-8)


@pytest.mark.parametrize("lam", [0.01, 0.1, 0.5])
def test_lasso_matches_sklearn_and_kkt(xy, lam):
    x, y = xy
    b = linear.lasso(x, y, lam)
    want = Lasso(alpha=lam, fit_intercept=False, tol=1e-12, max_iter=100_000).fit(x, y).coef_
    np.testing.assert_allclose(b, want, atol=1e-6)
    g = x.T @ (y - x @ b) / len(y)
    assert (np.abs(g[b == 0]) <= lam + 1e-7).all()
    np.testing.assert_allclose(g[b != 0], lam * np.sign(b[b != 0]), atol=1e-6)


def test_logistic_matches_sklearn(xy):
    x, y = xy
    z = (y > 0).astype(float)
    b = linear.logistic(x, z, lam=2.0)
    want = LogisticRegression(C=0.5, tol=1e-10, max_iter=10_000).fit(x, z)
    np.testing.assert_allclose(b[1:], want.coef_[0], rtol=1e-4)
    np.testing.assert_allclose(b[0], want.intercept_[0], atol=1e-4)


def test_pca_reconstructs(xy):
    x, _ = xy
    mean, v, ratio = linear.pca(x, 8)
    np.testing.assert_allclose((x - mean) @ v.T @ v + mean, x, atol=1e-9)
    np.testing.assert_allclose(v @ v.T, np.eye(8), atol=1e-10)
    assert abs(ratio.sum() - 1) < 1e-12


def test_kalman_steady_state_and_noise_reduction():
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.normal(0, 0.5, 4000))
    y = x + rng.normal(0, 1.0, 4000)
    m, v, _ = timeseries.LocalLevel(0.25, 1.0).filter(y)
    # Riccati fixed point: p = q/2 + sqrt(q^2/4 + q r) prior, posterior p r / (p + r).
    prior = 0.125 + np.sqrt(0.125**2 + 0.25)
    assert abs(v[-1] - prior / (prior + 1)) < 1e-9
    assert np.mean((m[100:] - x[100:]) ** 2) < 0.7 * np.mean((y[100:] - x[100:]) ** 2)
    fit = timeseries.LocalLevel.fit(y)
    assert abs(fit.q - 0.25) < 0.08 and abs(fit.r - 1) < 0.12


def test_kalman_matches_brute_force_gaussian():
    y = np.array([0.3, 1.1, 0.7, 2.0, 1.4])
    q, r = 0.4, 0.9
    m, v, _ = timeseries.LocalLevel(q, r).filter(y)
    # Diffuse start: x_0 ~ N(y_0, r) given y_0; condition the joint Gaussian on the rest directly.
    n = len(y)
    cov = np.array([[r + q * min(i, j) for j in range(n)] for i in range(n)])
    obs = cov[1:, 1:] + r * np.eye(n - 1)
    k = cov[-1, 1:] @ np.linalg.inv(obs)
    assert abs(m[-1] - (y[0] + k @ (y[1:] - y[0]))) < 1e-10
    assert abs(v[-1] - (cov[-1, -1] - k @ cov[-1, 1:])) < 1e-10


def test_garch_recovers_parameters():
    rng = np.random.default_rng(3)
    n, v = 4000, 1.0
    r = np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(v) * rng.standard_normal()
        v = 0.05 + 0.1 * r[t] ** 2 + 0.85 * v
    g = timeseries.garch11(r)
    assert abs(g.alpha - 0.1) < 0.04 and abs(g.beta - 0.85) < 0.07


def test_two_scale_rv_beats_naive_under_noise():
    rng = np.random.default_rng(4)
    p = np.cumsum(rng.normal(0, 0.01, 20_000))
    y = p + rng.normal(0, 0.03, len(p))
    true = 20_000 * 1e-4
    naive = np.sum(np.diff(y) ** 2)
    assert abs(timeseries.two_scale_rv(y, 100) - true) < 0.25 * true < abs(naive - true)


def test_ar_and_ljung_box():
    rng = np.random.default_rng(5)
    x = np.zeros(5000)
    e = rng.standard_normal(5000)
    for t in range(2, 5000):
        x[t] = 0.5 * x[t - 1] - 0.3 * x[t - 2] + e[t]
    np.testing.assert_allclose(timeseries.ar_fit(x, 2), [0.5, -0.3], atol=0.05)
    assert timeseries.ljung_box(x, 10)[1] < 1e-10 < 0.001 < timeseries.ljung_box(e, 10)[1]


def test_block_statistics_match_direct():
    rng = np.random.default_rng(6)
    ts = np.sort(rng.integers(0, 10**12, 3000))
    x, y = rng.standard_normal((2, 3000))
    y = y + 0.2 * x
    i = bs.ic(ts, x, y, 10**10)
    assert abs(i.estimate - np.corrcoef(x, y)[0, 1]) < 1e-12
    assert i.lo < i.estimate < i.hi and i.p < 0.01
    r = bs.oos_r2(ts, y, 0.2 * x, 10**10)
    assert abs(r.estimate - metrics.r2(y, 0.2 * x)) < 1e-12


def test_block_bootstrap_coverage_with_overlapping_labels():
    """The reason for blocks: an i.i.d. interval on overlapping returns is badly overconfident."""
    rng = np.random.default_rng(7)
    naive = block = 0
    reps = 150
    for r in range(reps):
        e = rng.standard_normal(3050)
        y = np.convolve(e, np.ones(50), "valid")[:3000]  # overlapping sums
        x = np.zeros(3000)
        u = rng.standard_normal(3000)
        for t in range(1, 3000):
            x[t] = 0.97 * x[t - 1] + u[t]
        ts = np.arange(3000)
        naive += abs(np.corrcoef(x, y)[0, 1]) < 1.96 / np.sqrt(3000)
        i = bs.ic(ts, x, y, 150, n_draws=400, seed=r, run=1)
        block += i.lo < 0 < i.hi
    assert naive / reps < 0.5
    assert block / reps > 0.8


def test_multiple_testing_by_hand():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(multiple.holm(p), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(multiple.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_max_t_controls_error_and_keeps_power():
    rng = np.random.default_rng(8)
    false = 0
    for s in range(120):
        common = rng.standard_normal((80, 1))
        x = common + 0.5 * rng.standard_normal((80, 20))
        false += (multiple.max_t(x, 300, s, run=1)[1] < 0.05).any()
    assert false / 120 < 0.12
    x[:, 3] += 1.0
    assert multiple.max_t(x, 1000)[1][3] < 0.05


def test_proper_scores():
    rng = np.random.default_rng(9)
    y = rng.normal(1, 2, 20_000)
    good = metrics.gaussian_crps(y, 1, 2).mean()
    assert good < metrics.gaussian_crps(y, 1, 1).mean()
    assert good < metrics.gaussian_crps(y, 0, 2).mean()
    assert abs(good - 2 / np.sqrt(np.pi)) < 0.03
    cov = metrics.coverage(y, 1, 2)
    assert all(abs(v - q) < 0.01 for q, v in cov.items())
    np.testing.assert_allclose(metrics.gaussian_nll(y[:5], 1, 2), -sps.norm(1, 2).logpdf(y[:5]))
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert abs(metrics.brier(p, np.array([0, 2])) - (0.14 + 0.06) / 2) < 1e-12
