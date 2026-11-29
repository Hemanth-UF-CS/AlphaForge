"""Negative and positive controls, and tests on instruments and regimes the model has not seen."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from alphaforge import _core
from alphaforge.data import afmd, synthetic
from alphaforge.experiments import baselines, panel
from alphaforge.experiments.baselines import BLOCK_NS, CLIP
from alphaforge.experiments.panel import Panel, Scaler
from alphaforge.experiments.tracker import Run
from alphaforge.models import tabular
from alphaforge.validation import bootstrap as bs
from alphaforge.validation import multiple


def _oof_ic(p: Panel, fs, make, train_y: np.ndarray | None = None, x: np.ndarray | None = None):
    """Walk-forward IC per horizon, optionally with replaced training labels or features."""
    q = Panel(p.symbols, p.names, p.x if x is None else x, p.y, p.ts, p.sym, p.row)
    preds, ys, rows = [], [], []
    for f in fs:
        sc = Scaler.fit(q, f.train)
        yt = np.clip(sc.y(q, f.train), -CLIP, CLIP) if train_y is None else train_y[f.train]
        yv = np.clip(sc.y(q, f.valid), -CLIP, CLIP) if train_y is None else train_y[f.valid]
        m = make().fit(sc.x(q, f.train), yt, sc.x(q, f.valid), yv)
        preds.append(m.predict(sc.x(q, f.test)))
        ys.append(np.clip(sc.y(q, f.test), -CLIP, CLIP))
        rows.append(f.test)
    pred, y, r = (np.concatenate(v) for v in (preds, ys, rows))
    return pred, y, p.ts[r]


def shifted_labels(p: Panel, sc: Scaler, rng: np.random.Generator) -> np.ndarray:
    """Labels rotated in time within each symbol by at least ten minutes' worth of rows. Keeps their
    distribution and autocorrelation, breaks their tie to the features."""
    y = np.clip(sc.y(p, np.arange(len(p))), -CLIP, CLIP)
    for k in range(len(p.symbols)):
        r = np.flatnonzero(p.sym == k)
        lo = len(r) // 8
        y[r] = np.roll(y[r], int(rng.integers(lo, len(r) - lo)), axis=0)
    return y


def ar1_features(p: Panel, k: int, rng: np.random.Generator) -> np.ndarray:
    """Persistent noise per symbol, unrelated to anything."""
    out = np.empty((len(p), k), np.float32)
    e = rng.standard_normal((len(p), k))
    rho = np.linspace(0.5, 0.999, k)
    for s in range(len(p.symbols)):
        r = np.flatnonzero(p.sym == s)
        x = np.zeros(k)
        for i in r:
            x = rho * x + np.sqrt(1 - rho**2) * e[i]
            out[i] = x
    return out


def controls(run: Run) -> None:
    c = run.config
    run.use_day("dev")
    p = panel.load("dev")
    fs = baselines.folds(p, c)
    rng = np.random.default_rng(c["seed"])
    h1 = 1  # one second
    out: dict[str, object] = {}

    shuffled = {"ridge": [], "boosted trees": []}
    sc0 = Scaler.fit(p, fs[0].train)
    for name, make, reps in (
        ("ridge", tabular.Ridge, c["ridge_repeats"]),
        ("boosted trees", tabular.Boosted, c["tree_repeats"]),
    ):
        for _ in range(reps):
            y = shifted_labels(p, sc0, rng)
            pred, yt, ts = _oof_ic(p, fs, make, train_y=y)
            shuffled[name].append(
                {
                    "ic": [
                        bs.ic(ts, pred[:, j], yt[:, j], BLOCK_NS, n_draws=500).row()
                        for j in range(6)
                    ]
                }
            )
    out["shifted_labels"] = {
        n: {
            "repeats": len(v),
            "mean_ic_by_horizon": np.mean([[q["estimate"] for q in r["ic"]] for r in v], axis=0),
            "max_abs_ic": float(np.max([[abs(q["estimate"]) for q in r["ic"]] for r in v])),
            "share_significant_5pct": float(np.mean([[q["p"] < 0.05 for q in r["ic"]] for r in v])),
        }
        for n, v in shuffled.items()
    }

    noise = ar1_features(p, len(p.names), rng)
    ics = {}
    for name, make in (("ridge", tabular.Ridge), ("boosted trees", tabular.Boosted)):
        pred, y, ts = _oof_ic(p, fs, make, x=noise)
        ics[name] = [bs.ic(ts, pred[:, j], y[:, j], BLOCK_NS, n_draws=1000).row() for j in range(6)]
    out["noise_features"] = ics
    sc = Scaler.fit(Panel(p.symbols, p.names, noise, p.y, p.ts, p.sym, p.row), fs[0].train)
    yy = np.clip(sc.y(p, fs[0].train), -CLIP, CLIP)
    ps = [
        bs.ic(p.ts[fs[0].train], noise[fs[0].train, j], yy[:, h], BLOCK_NS, n_draws=500).p
        for j in range(noise.shape[1])
        for h in (1, 3)
    ]
    out["noise_univariate"] = {
        "tests": len(ps),
        "raw_below_5pct": float(np.mean(np.array(ps) < 0.05)),
        "bh_discoveries": int((multiple.benjamini_hochberg(np.array(ps)) < 0.1).sum()),
    }

    # What "significant" means for a fit to wrong labels. A linear score with random weights is a
    # random mixture of informative features, so on the real ones it usually does correlate with the
    # future, with a random sign. On noise features the same test must reject at its nominal rate.
    rows = np.concatenate([f.test for f in fs])
    yr = np.clip(sc0.y(p, rows), -CLIP, CLIP)[:, h1]
    rand: dict[str, list] = {"real features": [], "noise features": []}
    for label, x in (("real features", sc0.x(p, rows)), ("noise features", noise[rows])):
        for _ in range(c["random_directions"]):
            q = x @ rng.standard_normal(x.shape[1])
            rand[label].append(bs.ic(p.ts[rows], q, yr, BLOCK_NS, n_draws=400))
    out["random_directions"] = {
        k: {
            "draws": len(v),
            "share_significant_5pct": float(np.mean([i.p < 0.05 for i in v])),
            "ic_mean": float(np.mean([i.estimate for i in v])),
            "ic_sd": float(np.std([i.estimate for i in v])),
        }
        for k, v in rand.items()
    }

    # Positive control: one feature replaced by noise plus a fraction of the future.
    lab = np.clip(p.y[:, h1, 0] / sc0.y_scale[p.sym][:, h1], -CLIP, CLIP)
    a, y, ts = _oof_ic(p, fs, tabular.Ridge)
    out["planted_leak"] = []
    for strength in (0.1, 0.2, 0.5):
        leak = p.x.copy()
        leak[:, 0] = strength * lab + rng.standard_normal(len(p))
        b, _, _ = _oof_ic(p, fs, tabular.Ridge, x=leak)
        gain = bs.diebold_mariano(
            ts, (y[:, h1] - b[:, h1]) ** 2, (y[:, h1] - a[:, h1]) ** 2, BLOCK_NS, n_draws=1000
        )
        out["planted_leak"].append({"strength": strength, "mse_gain": gain.row()})

    out["synthetic_market"] = [
        synthetic_market(s, seed) for s in (0.0, 0.5, 1.0) for seed in c["seeds"]
    ]
    run.log(**out)


def synthetic_market(signal: float, seed: int) -> dict:
    """The whole pipeline on zero-intelligence flow with a latent tilt of known strength. The test is
    on the part of the latent state that trading reveals, with everything else mechanical."""
    with tempfile.TemporaryDirectory() as d:
        cfg = synthetic.ZIConfig(
            events=60_000, seconds=2400.0, seed=seed, signal=signal, signal_tau=60.0
        )
        synthetic.generate(Path(d) / "s.itch", cfg)
        _core.convert_itch(f"{d}/s.itch", f"{d}/s.afmd", list(cfg.symbols))
        events = {s: afmd.read_symbol(Path(d) / "s.afmd", s) for s in cfg.symbols}
    p = panel.build(events)
    fs = baselines.folds(p, {"folds": 3})
    flow = [i for i, n in enumerate(p.names) if n.startswith("svol")]
    out: dict[str, object] = {"signal": signal, "seed": seed, "rows": len(p)}
    for name, cols in (("all features", None), ("signed volume only", flow)):
        o = baselines.walk_forward(p, {"m": lambda cols=cols: tabular.Ridge(columns=cols)}, fs)
        y = np.clip(o.y, -CLIP, CLIP)
        out[name] = [
            bs.ic(p.ts[o.rows], o.pred["m"][:, j], y[:, j], 30_000_000_000, n_draws=500).row()
            for j in (2, 3, 4, 5)
        ]
    return out


def holdout(run: Run) -> None:
    """Unseen instruments, and unseen volatility regimes."""
    c = run.config
    run.use_day("dev")
    p = panel.load("dev")
    fs = baselines.folds(p, c)
    groups = [list(range(g, len(p.symbols), c["groups"])) for g in range(c["groups"])]
    make = {"ridge": tabular.Ridge, "boosted trees": tabular.Boosted}
    res: dict[str, list] = {n: [] for n in make}
    ys, rows = [], []
    for g in groups:
        for f in fs:
            own = np.isin(p.sym, g)
            test = f.test[own[f.test]]
            tr, va = f.train[~own[f.train]], f.valid[~own[f.valid]]
            # Scaling of the unseen names uses their own past features and label spread, which a
            # trader would have; no model coefficient has seen them.
            sc = Scaler.fit(p, f.train)
            xt, xv, xs = (sc.x(p, r) for r in (tr, va, test))
            yt, yv = (np.clip(sc.y(p, r), -CLIP, CLIP) for r in (tr, va))
            for n, m in make.items():
                res[n].append(m().fit(xt, yt, xv, yv).predict(xs))
            ys.append(np.clip(sc.y(p, test), -CLIP, CLIP))
            rows.append(test)
    r = np.concatenate(rows)
    order = np.argsort(r)
    r, y = r[order], np.concatenate(ys)[order]
    seen = baselines.walk_forward(p, make, fs)
    pos = np.argsort(seen.rows)
    assert np.array_equal(seen.rows[pos], r)
    ts = p.ts[r]
    inst = []
    for n in make:
        un = np.concatenate(res[n])[order]
        sn = seen.pred[n][pos]
        for j, h in enumerate(p.horizons):
            inst.append(
                {
                    "model": n,
                    "horizon_s": h / 1e9,
                    "ic_seen": bs.ic(ts, sn[:, j], y[:, j], BLOCK_NS, n_draws=1000).row(),
                    "ic_unseen": bs.ic(ts, un[:, j], y[:, j], BLOCK_NS, n_draws=1000).row(),
                }
            )
    run.log(instrument_holdout=inst, groups=[[p.symbols[k] for k in g] for g in groups])

    rv = p.x[:, p.names.index("rvol_60s")]
    sp = p.x[:, p.names.index("spread")]
    regimes = []
    for label, v in (("volatility", rv), ("spread", sp)):
        # Terciles per symbol from the first fold's training rows only.
        tr = fs[0].train
        edge = np.stack(
            [np.quantile(v[tr][p.sym[tr] == k], [1 / 3, 2 / 3]) for k in range(len(p.symbols))]
        )[p.sym]
        bucket = (v > edge[:, 0]).astype(int) + (v > edge[:, 1])
        for b, name in enumerate(("low", "middle", "high")):
            m = bucket[r] == b
            for j in (1, 3):
                regimes.append(
                    {
                        "by": label,
                        "bucket": name,
                        "n": int(m.sum()),
                        "horizon_s": p.horizons[j] / 1e9,
                    }
                    | {
                        n: bs.ic(
                            ts[m], seen.pred[n][pos][m, j], y[m, j], BLOCK_NS, n_draws=1000
                        ).row()
                        for n in make
                    }
                )
        if label == "volatility":
            cross = []
            for trained, tested in ((0, 2), (2, 0)):
                preds, yy, tt = [], [], []
                for f in fs:
                    a, b2 = f.train[bucket[f.train] == trained], f.valid[bucket[f.valid] == trained]
                    t = f.test[bucket[f.test] == tested]
                    sc = Scaler.fit(p, f.train)
                    fit = tabular.Boosted().fit(
                        sc.x(p, a), np.clip(sc.y(p, a), -CLIP, CLIP),
                        sc.x(p, b2), np.clip(sc.y(p, b2), -CLIP, CLIP),
                    )  # fmt: skip
                    preds.append(fit.predict(sc.x(p, t)))
                    yy.append(np.clip(sc.y(p, t), -CLIP, CLIP))
                    tt.append(p.ts[t])
                pr, yc, tc = (np.concatenate(q) for q in (preds, yy, tt))
                cross.append(
                    {
                        "trained_on": ("low", "", "high")[trained],
                        "tested_on": ("low", "", "high")[tested],
                    }
                    | {
                        f"ic_{p.horizons[j] / 1e9:g}s": bs.ic(
                            tc, pr[:, j], yc[:, j], BLOCK_NS, n_draws=1000
                        ).row()
                        for j in (1, 3)
                    }
                )
            run.log(regime_transfer=cross)
    run.log(regimes=regimes)
