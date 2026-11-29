import numpy as np
import pytest
import torch

from alphaforge.experiments import panel
from alphaforge.experiments.panel import Panel, Scaler
from alphaforge.models import calibration, nets, tabular
from alphaforge.validation import leakage, metrics


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 6)).astype(np.float32)
    beta = np.array([[1.0, 0.2], [0, 0.5], [0, 0], [0, 0], [0.3, 0], [0, 0]])
    y = (x @ beta + rng.standard_normal((3000, 2))).astype(np.float32)
    return x[:2000], y[:2000], x[2000:2500], y[2000:2500], x[2500:], y[2500:]


@pytest.mark.parametrize("make", [tabular.Ridge, tabular.Lasso, lambda: tabular.PCARidge(6)])
def test_linear_models_recover_signal(data, make):
    xt, yt, xv, yv, xs, ys = data
    p = make().fit(xt, yt, xv, yv).predict(xs)
    assert metrics.r2(ys[:, 0], p[:, 0]) > 0.4


def test_trees_choose_rounds_on_validation(data):
    xt, yt, xv, yv, xs, ys = data
    m = tabular.Boosted(rounds=60, min_leaf=50).fit(xt, yt, xv, yv)
    assert metrics.r2(ys[:, 0], m.predict(xs)[:, 0]) > 0.3
    noise = np.random.default_rng(1).standard_normal(yt.shape)
    m = tabular.Boosted(rounds=60, min_leaf=50).fit(xt, noise, xv, np.zeros_like(yv) + 5)
    assert m.predict(xs).shape == (500, 2)


def test_ridge_on_column_subset_ignores_the_rest(data):
    xt, yt, xv, yv, xs, _ = data
    m = tabular.Ridge(columns=[0, 4]).fit(xt, yt, xv, yv)
    other = xs.copy()
    other[:, [1, 2, 3, 5]] = 99
    assert np.array_equal(m.predict(xs), m.predict(other))


def toy_panel(n=600):
    rng = np.random.default_rng(2)
    sym = np.repeat([0, 1], n // 2).astype(np.int16)
    ts = np.tile(np.arange(n // 2) * 10**9, 2)
    return Panel(
        ["A", "B"], [f"f{i}" for i in range(4)], rng.normal(3, 2, (n, 4)).astype(np.float32),
        rng.normal(0, 2, (n, 2, 2)).astype(np.float32), ts, sym, np.arange(n), (10**9, 2 * 10**9), (0, 10**6),
    )  # fmt: skip


def test_scaler_uses_training_rows_only():
    p = toy_panel()
    train = np.flatnonzero(p.ts < 200 * 10**9)

    def fit(x):
        q = Panel(p.symbols, p.names, p.x.copy(), p.y, p.ts, p.sym, p.row, p.horizons, p.latencies)
        q.x[train] = x
        s = Scaler.fit(q, train)
        return np.concatenate([s.lo, s.hi, s.mean, s.std])

    leakage.check_train_only(fit, p.x, train)
    z = Scaler.fit(p, train).x(p, train)
    for k in (0, 1):
        np.testing.assert_allclose(z[p.sym[train] == k].mean(0), 0, atol=1e-5)
        np.testing.assert_allclose(z[p.sym[train] == k].std(0), 1, atol=1e-5)


def test_test_day_is_locked():
    with pytest.raises(panel.Locked):
        panel.load("test")
    with pytest.raises(panel.Locked):
        panel.load_events("test")


def test_windows_never_cross_symbols_or_look_ahead():
    stream = torch.arange(20.0)[:, None]
    first = torch.tensor([0, 0, 10, 10])
    at = torch.tensor([2, 9, 10, 14])
    w = nets.Windows(stream, first, at, 4)(torch.arange(4))[:, :, 0]
    assert w.tolist() == [[0, 0, 1, 2], [6, 7, 8, 9], [0, 0, 0, 10], [11, 12, 13, 14]]


@pytest.mark.parametrize("make,shape", [
    (lambda: nets.GRUNet(5, 3), (4, 8, 5)),
    (lambda: nets.LSTMNet(5, 3), (4, 8, 5)),
    (lambda: nets.DeepLOB(3, width=4, hidden=8), (4, 32, 40)),
])  # fmt: skip
def test_shapes_and_gradients(make, shape):
    nets.seed_all(0)
    m = make()
    out = m(torch.randn(*shape))
    assert out.shape == (shape[0], 3)
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_deeplob_paper_size():
    # The paper reports roughly 60k weights before counting conventions; ours, with its fully
    # specified inception and LSTM widths, is the public reference implementation's size.
    assert 130_000 < nets.count(nets.DeepLOB(3)) < 160_000


def test_training_is_deterministic_on_cpu(data):
    xt, yt, xv, yv, xs, _ = data
    y3, v3 = np.repeat(yt[:, :, None], 2, 2), np.repeat(yv[:, :, None], 2, 2)
    cfg = nets.TrainConfig(epochs=2, batch=256, device="cpu", seed=3)

    def fit():
        e = nets.LatencyEnsemble((0, 10**9), members=2, hidden=16, cfg=cfg).fit(xt, y3, xv, v3)
        return e.predict(xs, 0)[0]

    assert np.array_equal(fit(), fit())


def test_latency_conditioning_learns_decay():
    """Signal shrinks with latency by a known factor; one conditioned network has to follow it."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((6000, 3)).astype(np.float32)
    lat = (0, 10_000_000, 1_000_000_000)
    y = np.stack(
        [x[:, :1] * a + 0.3 * rng.standard_normal((6000, 1)) for a in (1.0, 0.5, 0.0)], axis=2
    )
    y = y.astype(np.float32)
    cfg = nets.TrainConfig(epochs=40, patience=8, batch=256, device="cpu", seed=0, lr=3e-3)
    e = nets.LatencyEnsemble(lat, members=2, hidden=32, cfg=cfg)
    e.fit(x[:5000], y[:5000], x[5000:], y[5000:])
    slope = [float(np.polyfit(x[5000:, 0], e.predict(x[5000:], v)[0][:, 0], 1)[0]) for v in lat]
    assert abs(slope[0] - 1) < 0.15 and abs(slope[1] - 0.5) < 0.15 and abs(slope[2]) < 0.15
    _, alea, epi = e.predict(x[5000:], 0)
    assert abs(np.sqrt(alea.mean()) - 0.3) < 0.1 and (epi >= 0).all()


def test_heteroscedastic_variance_is_learned():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, (8000, 2)).astype(np.float32)
    sd = np.where(x[:, 1] > 0, 2.0, 0.5)
    y = (sd * rng.standard_normal(8000))[:, None, None].astype(np.float32)
    cfg = nets.TrainConfig(epochs=40, patience=8, batch=256, device="cpu", seed=1, lr=3e-3)
    e = nets.LatencyEnsemble((0,), members=1, hidden=32, cfg=cfg).fit(
        x[:7000], y[:7000], x[7000:], y[7000:]
    )
    _, a, _ = e.predict(x[7000:], 0)
    hi = np.sqrt(a[x[7000:, 1] > 0.2].mean())
    lo = np.sqrt(a[x[7000:, 1] < -0.2].mean())
    assert 1.5 < hi < 2.5 and lo < 0.9


def test_calibrators():
    rng = np.random.default_rng(6)
    s = rng.normal(0, 1, 20_000)
    p_true = 1 / (1 + np.exp(-(0.5 + 2 * s)))
    y = rng.random(20_000) < p_true
    for c in (calibration.Platt(), calibration.Isotonic()):
        p = c.fit(s[:10_000], y[:10_000].astype(float)).predict(s[10_000:])
        assert metrics.ece(p, y[10_000:]) < 0.02
    r = calibration.conformal_radius(rng.standard_normal(5000), 0.9)
    assert abs(r - 1.645) < 0.08
    assert calibration.variance_scale(
        2 * rng.standard_normal(9999), 0, np.ones(9999)
    ) == pytest.approx(4, rel=0.06)
