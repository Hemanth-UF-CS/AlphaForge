"""Walk-forward comparison of tabular models, and what the comparison needs: out-of-fold
predictions, block inference, multiplicity."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from alphaforge.experiments import panel
from alphaforge.experiments.panel import Panel, Scaler
from alphaforge.experiments.tracker import Run
from alphaforge.models import tabular
from alphaforge.stats import timeseries
from alphaforge.validation import bootstrap as bs
from alphaforge.validation import metrics, multiple, splits

BLOCK_NS = 60_000_000_000
CLIP = 5.0  # training labels, in standard deviations


def tabular_models(p: Panel, seed: int = 0) -> dict[str, Callable[[], object]]:
    col = p.names.index
    return {
        "ofi only": lambda: tabular.Ridge(columns=[col("ofi1_10s")]),
        "imbalance only": lambda: tabular.Ridge(columns=[col("qi1"), col("micro_dev")]),
        "pca10 + ridge": lambda: tabular.PCARidge(10),
        "ridge": lambda: tabular.Ridge(),
        "lasso": lambda: tabular.Lasso(),
        "boosted trees": lambda: tabular.Boosted(seed=seed),
    }


@dataclass
class OOF:
    """Out-of-fold predictions in scaled units, with the scale that takes them back to ticks."""

    rows: np.ndarray
    fold: np.ndarray
    y: np.ndarray  # scaled labels [n, H]
    scale: np.ndarray  # [n, H]
    pred: dict[str, np.ndarray]


def folds(p: Panel, cfg: dict) -> list[splits.Fold]:
    wf = splits.PurgedWalkForward(
        cfg.get("folds", 4), cfg.get("first_test", 0.42), embargo_ns=int(5e9)
    )
    out = list(wf.split(p.ts, p.end))
    for f in out:
        splits.check_fold(p.ts, p.end, f, wf.embargo_ns)
    return out


def walk_forward(p: Panel, models: dict, fs: list[splits.Fold], latency: int = 0) -> OOF:
    parts: list[tuple] = []
    for k, f in enumerate(fs):
        sc = Scaler.fit(p, f.train)
        xt, xv, xs = (sc.x(p, r) for r in (f.train, f.valid, f.test))
        yt, yv = (np.clip(sc.y(p, r, latency), -CLIP, CLIP) for r in (f.train, f.valid))
        preds = {n: make().fit(xt, yt, xv, yv).predict(xs) for n, make in models.items()}
        parts.append(
            (
                f.test,
                np.full(len(f.test), k),
                sc.y(p, f.test, latency),
                sc.y_scale[p.sym[f.test]],
                preds,
            )
        )
    rows, fold, y, scale = (np.concatenate([q[i] for q in parts]) for i in range(4))
    pred = {n: np.concatenate([q[4][n] for q in parts]) for n in models}
    return OOF(rows, fold, y, scale, pred)


def score(p: Panel, o: OOF, reference: str | None = None, draws: int = 2000) -> list[dict]:
    """IC and R^2 of every model at every horizon. Labels are clipped at 5 standard deviations, as
    in training, so that a handful of book gaps does not decide the table."""
    out = []
    ts = p.ts[o.rows]
    y = np.clip(o.y, -CLIP, CLIP)
    for name, pred in o.pred.items():
        for j, h in enumerate(p.horizons):
            i = bs.ic(ts, pred[:, j], y[:, j], BLOCK_NS, n_draws=draws)
            r = bs.oos_r2(ts, y[:, j], pred[:, j], BLOCK_NS, n_draws=draws)
            row = {
                "model": name,
                "horizon_s": h / 1e9,
                "ic": i.row(),
                "r2": r.row(),
                "rank_ic": metrics.spearman(pred[:, j], y[:, j]),
            }
            if reference and name != reference:
                d = bs.diebold_mariano(
                    ts,
                    (y[:, j] - pred[:, j]) ** 2,
                    (y[:, j] - o.pred[reference][:, j]) ** 2,
                    BLOCK_NS,
                    n_draws=draws,
                )
                row["dm_vs_" + reference] = d.row()
            out.append(row)
    adj = multiple.holm(np.array([r["ic"]["p"] for r in out]))
    fdr = multiple.benjamini_hochberg(np.array([r["ic"]["p"] for r in out]))
    for r, a, b in zip(out, adj, fdr):
        r["ic_p_holm"], r["ic_q_bh"] = float(a), float(b)
    return out


def per_symbol_ic(p: Panel, o: OOF, name: str) -> list[dict]:
    out = []
    for k, s in enumerate(p.symbols):
        m = p.sym[o.rows] == k
        y = np.clip(o.y[m], -CLIP, CLIP)
        out.append(
            {"symbol": s, "n": int(m.sum())}
            | {
                f"{h / 1e9:g}s": float(np.corrcoef(o.pred[name][m][:, j], y[:, j])[0, 1])
                for j, h in enumerate(p.horizons)
            }
        )
    return out


def baselines(run: Run) -> None:
    run.use_day("dev")
    p = panel.load("dev")
    fs = folds(p, run.config)
    o = walk_forward(p, tabular_models(p, run.config["seed"]), fs)
    run.log(
        rows=len(p),
        features=len(p.names),
        folds=[{"train": len(f.train), "valid": len(f.valid), "test": len(f.test)} for f in fs],
        blocks=int(bs.block_ids(p.ts[o.rows], BLOCK_NS).max() + 1),
        scores=score(p, o, "ridge"),
        per_symbol_ridge=per_symbol_ic(p, o, "ridge"),
        comparisons=len(o.pred) * len(p.horizons),
    )
    univariate(run, p, fs)


def univariate(run: Run, p: Panel, fs) -> None:
    """Each feature's IC on the training part of the first fold only, with FDR control: a picture of
    where the information is, not a selection step (no model uses it)."""
    rows = fs[0].train
    sc = Scaler.fit(p, rows)
    x, y = sc.x(p, rows), np.clip(sc.y(p, rows), -CLIP, CLIP)
    ts = p.ts[rows]
    out, ps = [], []
    for j, name in enumerate(p.names):
        for h in (1, 3):
            i = bs.ic(ts, x[:, j], y[:, h], BLOCK_NS, n_draws=1000)
            out.append(
                {"feature": name, "horizon_s": p.horizons[h] / 1e9, "ic": i.estimate, "p": i.p}
            )
            ps.append(i.p)
    q = multiple.benjamini_hochberg(np.array(ps))
    for r, v in zip(out, q):
        r["q"] = float(v)
    run.log(univariate=out, univariate_tests=len(out), univariate_significant=int((q < 0.1).sum()))


def volatility(run: Run) -> None:
    """One-step 10 s variance forecasts, and a Kalman view of the mid."""
    run.use_day("dev")
    rows = []
    for s, ev in panel.load_events("dev").items():
        from alphaforge.data.schema import OPEN_NS
        from alphaforge.features import sampling

        grid = np.arange(OPEN_NS + 120 * 10**9, ev["ts"][-1], 10 * 10**9)
        mid = sampling.mid_at(ev, grid) / 100.0
        r = np.diff(mid)
        n = len(r) // 2
        hi = np.quantile(np.abs(r[:n]), 0.99)
        r = np.clip(r, -hi, hi)
        floor = 0.05 * r[:n].var()
        g = timeseries.garch11(r[:n])
        cand = {
            "constant": np.full(len(r), r[:n].var()),
            "ewma 5 min": timeseries.ewma_var(r, 30),
            "ewma 1 min": timeseries.ewma_var(r, 6),
            "garch": g.variance(r, r[:n].var()),
        }
        row = {"symbol": s, "garch_alpha": g.alpha, "garch_beta": g.beta}
        row["ljung_box_p_r2"] = timeseries.ljung_box(r[:n] ** 2, 20)[1]
        for k, v in cand.items():
            v = np.maximum(v[n:], floor)
            row["qlike " + k] = float(np.mean(np.log(v) + r[n:] ** 2 / v))
        fine = sampling.mid_at(ev, np.arange(grid[0], grid[-1], 10**9)) / 100.0
        half = len(fine) // 2
        kf = timeseries.LocalLevel.fit(fine[:half])
        m, _, _ = kf.filter(fine)
        dev = (m - fine)[half:-5]
        fwd = fine[half + 5 :] - fine[half:-5]
        row["kalman_noise_share"] = kf.r / (kf.r + kf.q)
        row["kalman_ic_5s"] = float(
            np.corrcoef(dev, np.clip(fwd, *np.quantile(fwd, [0.005, 0.995])))[0, 1]
        )
        row["signature_ratio"] = float(
            (np.diff(fine[:half]) ** 2).sum() / (np.diff(fine[:half:30]) ** 2).sum()
        )
        rows.append(row)
    keys = [k for k in rows[0] if k.startswith("qlike")]
    run.log(
        symbols=rows,
        best_counts={k: int(sum(min(keys, key=lambda q: r[q]) == k for r in rows)) for k in keys},
        mean_qlike={k: float(np.mean([r[k] for r in rows])) for k in keys},
    )
