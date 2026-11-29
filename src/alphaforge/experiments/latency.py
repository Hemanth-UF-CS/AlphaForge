"""Signal decay with latency, and the latency-conditioned ensemble with its ablations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphaforge.experiments import baselines, panel
from alphaforge.experiments.baselines import BLOCK_NS, CLIP
from alphaforge.experiments.panel import Panel, Scaler
from alphaforge.experiments.tracker import Run
from alphaforge.models import nets, tabular
from alphaforge.models.calibration import variance_scale
from alphaforge.validation import bootstrap as bs
from alphaforge.validation import metrics


@dataclass
class Surface:
    """Out-of-fold output over every horizon and latency, scaled units."""

    rows: np.ndarray
    fold: np.ndarray
    scale: np.ndarray  # [n, H]
    y: np.ndarray  # [n, H, L], clipped
    mu: np.ndarray
    alea: np.ndarray
    epi: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.__dict__)

    @staticmethod
    def load(path: Path) -> Surface:
        d = np.load(path)
        return Surface(**{k: d[k] for k in d.files})


def scaled_labels(p: Panel, sc: Scaler, rows: np.ndarray) -> np.ndarray:
    y = p.y[rows] / sc.y_scale[p.sym[rows]][:, :, None]
    return np.clip(y, -CLIP, CLIP).astype(np.float32)


def fit_surface(p: Panel, sc: Scaler, train, valid, test, columns=None, **kw):
    """Ensemble fit on `train`, variance rescaled on `valid`, output on `test`."""
    cols = np.arange(p.x.shape[1]) if columns is None else np.asarray(columns)
    xt, xv, xs = (sc.x(p, r)[:, cols] for r in (train, valid, test))
    yt, yv = scaled_labels(p, sc, train), scaled_labels(p, sc, valid)
    seed = kw.pop("seed", 0)
    epochs = kw.pop("epochs", 25)
    cfg = nets.TrainConfig(epochs=epochs, batch=1024, device="cpu", seed=seed)
    ens = nets.LatencyEnsemble(p.latencies, cfg=cfg, **kw).fit(xt, yt, xv, yv)
    n, h = len(test), yt.shape[1] if not kw.get("horizons") else len(kw["horizons"])
    mu, alea, epi = (np.zeros((n, h, len(p.latencies)), np.float32) for _ in range(3))
    use = list(kw["horizons"]) if kw.get("horizons") else list(range(h))
    for j, lat in enumerate(p.latencies):
        m, a, e = ens.predict(xv, lat)
        k = variance_scale(yv[:, use, j], m, a + e)
        m, a, e = ens.predict(xs, lat)
        mu[:, :, j], alea[:, :, j], epi[:, :, j] = m, a * k, e * k
    return mu, alea, epi, ens


def surface(p: Panel, fs, columns=None, per_horizon: bool = False, **kw) -> Surface:
    parts = []
    for k, f in enumerate(fs):
        sc = Scaler.fit(p, f.train)
        if per_horizon:
            outs = [
                fit_surface(p, sc, f.train, f.valid, f.test, columns, horizons=(j,), **kw)[:3]
                for j in range(len(p.horizons))
            ]
            mu, alea, epi = (np.concatenate([o[i] for o in outs], axis=1) for i in range(3))
        else:
            mu, alea, epi, _ = fit_surface(p, sc, f.train, f.valid, f.test, columns, **kw)
        parts.append(
            (
                f.test,
                np.full(len(f.test), k),
                sc.y_scale[p.sym[f.test]],
                scaled_labels(p, sc, f.test),
                mu,
                alea,
                epi,
            )
        )
    return Surface(*(np.concatenate(c) for c in zip(*parts)))


def oof_path(name: str) -> Path:
    return Path("data/cache") / f"oof-{name}.npz"


def grid_scores(p: Panel, rows, y, mu, draws=1000) -> list[dict]:
    ts = p.ts[rows]
    return [
        {
            "horizon_s": h / 1e9,
            "latency_s": lat / 1e9,
            "ic": bs.ic(ts, mu[:, i, j], y[:, i, j], BLOCK_NS, n_draws=draws).row(),
            "r2": bs.oos_r2(ts, y[:, i, j], mu[:, i, j], BLOCK_NS, n_draws=draws).row(),
        }
        for i, h in enumerate(p.horizons)
        for j, lat in enumerate(p.latencies)
    ]


def latency(run: Run) -> None:
    c = run.config
    run.use_day("dev")
    p = panel.load("dev")
    fs = baselines.folds(p, c)
    n_lat = len(p.latencies)

    s = surface(p, fs, members=c["members"], epochs=c["epochs"], seed=c["seed"])
    s.save(oof_path("dev"))
    print("ensemble done", flush=True)

    variants: dict[str, np.ndarray] = {"latency-conditioned net": s.mu}
    for name, make in (("ridge", tabular.Ridge), ("boosted trees", tabular.Boosted)):
        per = [baselines.walk_forward(p, {name: make}, fs, j).pred[name] for j in range(n_lat)]
        variants[f"{name}, refit per latency"] = np.stack(per, axis=2).astype(np.float32)
        variants[f"{name}, trained at zero latency"] = np.repeat(
            per[0][:, :, None], n_lat, axis=2
        ).astype(np.float32)
        print(name, "done", flush=True)
    np.savez(oof_path("dev-trees"), mu=variants["boosted trees, refit per latency"], rows=s.rows)

    out = []
    for name, mu in variants.items():
        for r in grid_scores(p, s.rows, s.y, mu):
            out.append({"model": name} | r)
    # How much of each model's zero-latency IC is left, and when half is gone.
    decay = []
    for name in variants:
        for h in p.horizons:
            ic = [
                r["ic"]["estimate"] for r in out if r["model"] == name and r["horizon_s"] == h / 1e9
            ]
            below = [lat for lat, v in zip(p.latencies, ic) if v < ic[0] / 2]
            decay.append(
                {
                    "model": name,
                    "horizon_s": h / 1e9,
                    "ic_at_zero": ic[0],
                    "ic_at_100ms": ic[4],
                    "ic_at_1s": ic[5],
                    "first_grid_latency_below_half_s": below[0] / 1e9 if below else None,
                }
            )
    run.log(rows=len(s.rows), scores=out, decay=decay, calibration=calibration(p, s))
    # Is conditioning worth anything? Paired squared-error differences at the widest latency.
    run.log(
        paired=[
            {"a": a, "b": b, "horizon_s": h / 1e9, "latency_s": p.latencies[j] / 1e9}
            | paired(p, s, variants[a], variants[b], i, j)
            for a, b in (
                ("latency-conditioned net", "boosted trees, refit per latency"),
                ("boosted trees, refit per latency", "boosted trees, trained at zero latency"),
            )
            for i, h in enumerate(p.horizons)
            for j in (0, 4, 5)
        ]
    )


def paired(p, s: Surface, a, b, i, j) -> dict:
    y = s.y[:, i, j]
    d = bs.diebold_mariano(
        p.ts[s.rows], (y - a[:, i, j]) ** 2, (y - b[:, i, j]) ** 2, BLOCK_NS, n_draws=1000
    )
    return {"mse_gain": d.row()}


def calibration(p: Panel, s: Surface) -> list[dict]:
    out = []
    for i, h in enumerate(p.horizons):
        for j in (0, 4, 5):
            y, mu = s.y[:, i, j].astype(float), s.mu[:, i, j].astype(float)
            sd = np.sqrt(s.alea[:, i, j] + s.epi[:, i, j]).astype(float)
            const = np.full(len(y), np.sqrt(np.mean((y - mu) ** 2)))
            z = np.abs(y - mu) / sd
            # Does predicted uncertainty rank actual error?
            edges = np.quantile(sd, [0, 0.2, 0.4, 0.6, 0.8, 1])
            bins = np.clip(np.digitize(sd, edges[1:-1]), 0, 4)
            out.append(
                {
                    "horizon_s": h / 1e9,
                    "latency_s": p.latencies[j] / 1e9,
                    "coverage": metrics.coverage(y, mu, sd),
                    "coverage_const": metrics.coverage(y, mu, const),
                    "crps": float(metrics.gaussian_crps(y, mu, sd).mean()),
                    "crps_const": float(metrics.gaussian_crps(y, mu, const).mean()),
                    "nll": float(metrics.gaussian_nll(y, mu, sd).mean()),
                    "nll_const": float(metrics.gaussian_nll(y, mu, const).mean()),
                    "z_rms": float(np.sqrt(np.mean(z**2))),
                    "sd_error_rank_corr": metrics.spearman(sd, np.abs(y - mu)),
                    "reliability": [
                        {"sd": float(sd[bins == b].mean()),
                         "rmse": float(np.sqrt(np.mean((y - mu)[bins == b] ** 2)))}
                        for b in range(5)
                    ],
                    "epistemic_share": float(np.mean(s.epi[:, i, j]) / np.mean(sd**2)),
                }
            )  # fmt: skip
    return out


def feature_groups(names: list[str]) -> dict[str, list[int]]:
    def without(test):
        return [i for i, n in enumerate(names) if not test(n)]

    deep = ("qi3", "qi5", "qi10", "log_depth5")
    return {
        "no depth beyond the touch": without(lambda n: n in deep or "ofi5" in n or "ofi_l" in n),
        "no queue imbalance": without(lambda n: n in ("qi1", "micro_dev", *deep[:3])),
        "no order flow": without(lambda n: n.startswith(("ofi", "svol"))),
        "no past returns or volatility": without(lambda n: n.startswith(("mom", "rvol", "impact"))),
        "no event-time windows": without(lambda n: n.endswith("ev")),
        "no cancellations or activity": without(
            lambda n: n.startswith(("cancel", "nev", "tvol", "log_dt"))
        ),
    }


def ablation(run: Run) -> None:
    c = run.config
    run.use_day("dev")
    p = panel.load("dev")
    fs = baselines.folds(p, c)
    common = {"members": c["members"], "epochs": c["epochs"], "seed": c["seed"]}
    full = surface(p, fs, **common)
    variants = {"full": full}
    variants["no latency conditioning"] = surface(p, fs, conditioned=False, **common)
    variants["one network per horizon"] = surface(
        p, fs, per_horizon=True, **(common | {"members": c["members_small"]})
    )
    variants["constant variance"] = surface(p, fs, heteroscedastic=False, **common)
    variants["single member"] = surface(p, fs, **(common | {"members": 1}))
    for name, cols in feature_groups(p.names).items():
        variants[name] = surface(p, fs, columns=cols, **(common | {"members": c["members_small"]}))
        print(name, flush=True)
    variants["full, small ensemble"] = surface(p, fs, **(common | {"members": c["members_small"]}))

    hs = [i for i, h in enumerate(p.horizons) if h <= 10e9]
    ts = p.ts[full.rows]
    out = []
    for name, s in variants.items():
        small = name in feature_groups(p.names) or name == "one network per horizon"
        ref = variants["full, small ensemble"] if small else full
        row = {"variant": name, "reference": "full, small ensemble" if small else "full"}
        for label, js in (("no latency", [0]), ("1 s latency", [5]), ("all", range(6))):
            ic = np.mean([np.corrcoef(s.mu[:, i, j], s.y[:, i, j])[0, 1] for i in hs for j in js])
            se = np.mean([(s.y[:, i, j] - s.mu[:, i, j]) ** 2 for i in hs for j in js], axis=0)
            sr = np.mean([(s.y[:, i, j] - ref.mu[:, i, j]) ** 2 for i in hs for j in js], axis=0)
            s0 = np.mean([s.y[:, i, j] ** 2 for i in hs for j in js], axis=0)
            sd = np.sqrt(s.alea + s.epi).astype(float)
            crps = np.mean(
                [
                    metrics.gaussian_crps(s.y[:, i, j], s.mu[:, i, j], sd[:, i, j])
                    for i in hs
                    for j in js
                ],
                axis=0,
            )
            rsd = np.sqrt(ref.alea + ref.epi).astype(float)
            rcrps = np.mean(
                [
                    metrics.gaussian_crps(s.y[:, i, j], ref.mu[:, i, j], rsd[:, i, j])
                    for i in hs
                    for j in js
                ],
                axis=0,
            )
            row[label] = {
                "ic": float(ic),
                "r2": float(1 - se.sum() / s0.sum()),
                "crps": float(crps.mean()),
                # Positive: the variant is worse than the reference.
                "mse_increase": bs.mean(ts, se - sr, BLOCK_NS, n_draws=2000).row(),
                "crps_increase": bs.mean(ts, crps - rcrps, BLOCK_NS, n_draws=2000).row(),
            }
        out.append(row)
    run.log(variants=out, horizons_used_s=[p.horizons[i] / 1e9 for i in hs], comparisons=len(out))
