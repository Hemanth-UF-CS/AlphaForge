"""Sequence models on ITCH, and the FI-2010 replication."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from alphaforge.data import fi2010
from alphaforge.data.schema import Events
from alphaforge.experiments import baselines, panel
from alphaforge.experiments.panel import Panel, Scaler
from alphaforge.experiments.tracker import Run
from alphaforge.features import vectorized
from alphaforge.models import nets, tabular
from alphaforge.validation import metrics


def book_stream(ev: Events) -> np.ndarray:
    """[n, 40]: price distance from mid in ticks (clipped) and log size, level by level, in the
    (ask px, ask sz, bid px, bid sz) order DeepLOB expects."""
    b, a = ev["bid_px"], ev["ask_px"]
    two = (b[:, 0] > 0) & (a[:, 0] > 0)
    mid = np.where(two, (b[:, 0].astype(np.int64) + a[:, 0]) / 2.0, np.nan)
    mid = mid[np.maximum.accumulate(np.where(two, np.arange(len(mid)), 0))]
    out = np.zeros((len(mid), 40), np.float32)
    for m in range(10):
        for k, px, sz in ((0, a, ev["ask_sz"]), (2, b, ev["bid_sz"])):
            d = np.where(px[:, m] > 0, (px[:, m] - mid) / 100.0, 50.0 if k == 0 else -50.0)
            out[:, 4 * m + k] = np.nan_to_num(np.clip(d, -50, 50))
            out[:, 4 * m + k + 1] = np.log1p(sz[:, m])
    return out


def flow_stream(ev: Events) -> np.ndarray:
    """Stationary inputs in the spirit of Kolm, Turiel and Westray: per-event order flow."""
    inc = vectorized.increments(ev)

    def slog(v):
        return np.sign(v) * np.log1p(np.abs(v))

    b, a = ev["bid_px"][:, 0], ev["ask_px"][:, 0]
    two = (b > 0) & (a > 0)
    qb, qa = ev["bid_sz"][:, 0], ev["ask_sz"][:, 0]
    gap = np.diff(ev["ts"], prepend=ev["ts"][0])
    cols = [slog(inc[:, m]) for m in range(5)]
    cols += [slog(inc[:, vectorized.IDX["signed_vol"]]), np.log10(1.0 + gap)]
    cols += [np.where(two, np.clip((a - b) / 100.0, 0, 50), 50.0)]
    cols += [np.divide(qb - qa, qb + qa, out=np.zeros(len(qb)), where=qb + qa > 0)]
    cols += [np.clip(inc[:, vectorized.IDX["dmid"]] / 200.0, -10, 10)]
    return np.column_stack(cols).astype(np.float32)


def event_windows(p: Panel, events: dict[str, Events], fn, before_ns: int, length: int, dev):
    """Streams standardised per symbol with statistics of the time before `before_ns`."""
    parts, first, offset = [], {}, 0
    for k, s in enumerate(p.symbols):
        z = fn(events[s])
        past = z[events[s]["ts"] < before_ns]
        sd = past.std(axis=0)
        z = np.clip((z - past.mean(axis=0)) / np.where(sd > 1e-6, sd, 1.0), -8, 8)
        parts.append(z.astype(np.float32))
        first[k] = offset
        offset += len(z)
    start = np.array([first[k] for k in range(len(p.symbols))])[p.sym]
    return nets.Windows(
        torch.as_tensor(np.concatenate(parts), device=dev),
        torch.as_tensor(start, device=dev),
        torch.as_tensor(start + p.row, device=dev),
        length,
    )


def feature_windows(p: Panel, sc: Scaler, length: int, dev) -> nets.Windows:
    x = sc.x(p, np.arange(len(p)))
    start = np.searchsorted(p.sym, np.arange(len(p.symbols)))[p.sym]
    return nets.Windows(
        torch.as_tensor(x, device=dev),
        torch.as_tensor(start, device=dev),
        torch.arange(len(p), device=dev),
        length,
    )


def deep(run: Run) -> None:
    c = run.config
    run.use_day("dev")
    dev = nets.device(c.get("device", "auto"))
    nets.limit_memory()
    p = panel.load("dev")
    events = panel.load_events("dev")
    fs = baselines.folds(p, c)
    base = baselines.walk_forward(
        p, {"ridge": lambda: tabular.Ridge(), "boosted trees": lambda: tabular.Boosted()}, fs
    )
    h = len(p.horizons)
    kinds = {
        "GRU on features": lambda: nets.GRUNet(len(p.names), h),
        "GRU on order flow": lambda: nets.GRUNet(10, h),
        "CNN-LSTM on book": lambda: nets.DeepLOB(h, width=16, hidden=48),
    }
    info = []
    preds: dict[str, list[np.ndarray]] = {n: [] for n in kinds}
    seed_ic: dict[str, dict[int, list]] = {n: {} for n in kinds}
    for k, f in enumerate(fs):
        sc = Scaler.fit(p, f.train)
        y = np.clip(sc.y(p, np.arange(len(p))), -baselines.CLIP, baselines.CLIP)
        cut = int(p.ts[f.train].max()) + 1
        wins = {
            "GRU on features": lambda sc=sc: feature_windows(p, sc, c["feature_steps"], dev),
            "GRU on order flow": lambda cut=cut: event_windows(
                p, events, flow_stream, cut, c["event_steps"], dev
            ),
            "CNN-LSTM on book": lambda cut=cut: event_windows(
                p, events, book_stream, cut, c["event_steps"], dev
            ),
        }
        for name, make in kinds.items():
            win = wins[name]()
            acc = np.zeros((len(f.test), h))
            seeds = c["cnn_seeds"] if name.startswith("CNN") else c["seeds"]
            for seed in seeds:
                nets.seed_all(seed)
                model = make()
                t = time.time()
                cfg = nets.TrainConfig(
                    epochs=c["epochs"],
                    batch=c["cnn_batch"] if name.startswith("CNN") else c["batch"],
                    seed=seed,
                    patience=2,
                    device=dev.type,
                )
                fit = nets.fit_windows(model, win, y, f.train, f.valid, cfg)
                q = nets.predict_windows(model, win, f.test, dev)
                acc += q / len(seeds)
                seed_ic[name].setdefault(seed, []).append(q)
                info.append(
                    {
                        "model": name,
                        "fold": k,
                        "seed": seed,
                        "parameters": nets.count(model),
                        "epochs": fit["epochs"],
                        "valid_mse": fit["best"],
                        "seconds": round(time.time() - t, 1),
                    }
                )
                print(info[-1], flush=True)
                nets.release()
            preds[name].append(acc)
            del win
    o = base
    for name in kinds:
        o.pred[name] = np.concatenate(preds[name])
    o.pred["mean of trees and nets"] = np.mean(
        [o.pred["boosted trees"], *(o.pred[n] for n in kinds)], axis=0
    )
    yc = np.clip(o.y, -baselines.CLIP, baselines.CLIP)
    run.log(
        rows=len(p),
        training=info,
        scores=baselines.score(p, o, "boosted trees"),
        seed_spread=[
            {
                "model": n,
                "horizon_s": hz / 1e9,
                "ic_by_seed": [
                    float(np.corrcoef(np.concatenate(seed_ic[n][s])[:, j], yc[:, j])[0, 1])
                    for s in seed_ic[n]
                ],
            }
            for n in kinds
            for j, hz in enumerate(p.horizons)
        ],
    )


# ---- FI-2010 --------------------------------------------------------------------------------


def fi_rows(segment: np.ndarray, length: int) -> np.ndarray:
    """Rows with a full window inside one segment."""
    n = len(segment)
    k = np.arange(length - 1, n)
    return k[segment[k] == segment[k - length + 1]]


def fi_flow(book: np.ndarray) -> np.ndarray:
    """Order flow imbalance at ten levels from consecutive snapshots (sizes as distributed)."""
    out = np.zeros((len(book), 10), np.float32)
    for m in range(10):
        pa, qa, pb, qb = (book[:, 4 * m + k] for k in range(4))
        out[1:, m] = (
            (pb[1:] >= pb[:-1]) * qb[1:]
            - (pb[1:] <= pb[:-1]) * qb[:-1]
            - (pa[1:] <= pa[:-1]) * qa[1:]
            + (pa[1:] >= pa[:-1]) * qa[:-1]
        )
    return out


def _fi_scores(prob: np.ndarray, y: np.ndarray) -> dict:
    pred = prob.argmax(axis=1)
    return {
        "accuracy": float((pred == y).mean()),
        "f1": metrics.f1_macro(y, pred),
        "brier": metrics.brier(prob, y),
        "ece": metrics.ece(prob.max(axis=1), pred == y),
        "nll": float(-np.mean(np.log(np.maximum(prob[np.arange(len(y)), y], 1e-12)))),
    }


def fi2010_experiment(run: Run) -> None:
    """Setup 2 of the DeepLOB paper: first seven days to train, last three to test, decimal-precision
    normalisation, ten-level book, hundred-event windows. Fewer epochs and one seed."""
    c = run.config
    dev = nets.device(c.get("device", "auto"))
    nets.limit_memory()
    root = Path("data/fi2010")
    run.data["fi2010"] = (root / "manifest.json").read_text().strip()
    tr = fi2010.load(root, fi2010.TRAIN)
    parts = [fi2010.load(root, n) for n in fi2010.TESTS]
    te = fi2010.Block(
        np.concatenate([q.book for q in parts]),
        np.concatenate([q.labels for q in parts]),
        np.concatenate([q.segment + 1000 * i for i, q in enumerate(parts)]),
    )
    length = c["window"]
    n_tr = int(0.8 * len(tr.book))
    # The last 20% of training time is validation, with a gap of the longest label (100 events is
    # ten rows) plus the window so that no window straddles the cut.
    train = fi_rows(tr.segment, length)
    valid = train[train >= n_tr + length]
    train = train[train < n_tr - 10][:: c["train_stride"]]
    test = fi_rows(te.segment, length)
    out = []
    for k in c["horizons"]:
        j = fi2010.HORIZONS.index(k)
        yt, yv, ys = tr.labels[train, j], tr.labels[valid, j], te.labels[test, j]
        majority = np.bincount(yt, minlength=3) / len(yt)
        out.append(
            {"horizon": k, "model": "class frequencies"}
            | _fi_scores(np.tile(majority, (len(ys), 1)), ys.astype(int))
        )
        mean, sd = tr.book[:n_tr].mean(0), tr.book[:n_tr].std(0) + 1e-9
        flow_tr, flow_te = fi_flow(tr.book), fi_flow(te.book)
        fsd = flow_tr[:n_tr].std(0) + 1e-9

        def snap(book, flow, rows, mean=mean, sd=sd, fsd=fsd):
            z = (book[rows] - mean) / sd
            imb = [
                (book[rows, 4 * m + 3] - book[rows, 4 * m + 1])
                / (book[rows, 4 * m + 3] + book[rows, 4 * m + 1])
                for m in range(10)
            ]
            spread = (book[rows, 0] - book[rows, 2]) / book[rows, 0]
            cum = np.cumsum(flow, axis=0)
            roll = [(cum[rows] - cum[rows - w]) / fsd / np.sqrt(w) for w in (5, 20, 50)]
            return np.column_stack([z, *imb, spread / spread.std(), *roll])

        xa, xb = snap(tr.book, flow_tr, train), snap(te.book, flow_te, test)
        m, s = xa.mean(0), xa.std(0) + 1e-9
        lr = LogisticRegression(C=0.1, max_iter=200).fit((xa - m) / s, yt)
        out.append(
            {"horizon": k, "model": "logistic on snapshot + flow"}
            | _fi_scores(lr.predict_proba((xb - m) / s), ys.astype(int))
        )
        gb = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=31, learning_rate=0.08, min_samples_leaf=200,
            early_stopping=False, random_state=0,
        ).fit(xa, yt)  # fmt: skip
        out.append(
            {"horizon": k, "model": "boosted trees on snapshot + flow"}
            | _fi_scores(gb.predict_proba(xb), ys.astype(int))
        )
        for name, stream_tr, stream_te, make in (
            ("DeepLOB on book", tr.book, te.book, lambda: nets.DeepLOB(3)),
            (
                "GRU on order flow",
                np.clip(flow_tr / fsd, -8, 8),
                np.clip(flow_te / fsd, -8, 8),
                lambda: nets.GRUNet(10, 3, 64),
            ),
        ):
            r = _fi_net(c, dev, make, stream_tr, stream_te, train, valid, test, yt, yv, ys)
            out.append(
                {"horizon": k, "model": name} | _fi_scores(r["prob"], ys.astype(int)) | r["info"]
            )
            print(out[-1], flush=True)
            nets.release()
        run.log(scores=out)
        run.save()  # each horizon takes a while
    run.log(
        train=len(train), valid=len(valid), test=len(test), scores=out,
        note="one seed, few epochs; not the paper's training budget",
    )  # fmt: skip


def _fi_net(c, dev, make, st, se, train, valid, test, yt, yv, ys) -> dict:
    nets.seed_all(c["seed"])
    model = make()

    def win(stream, rows):
        at = torch.as_tensor(rows, device=dev)
        zero = torch.zeros(len(rows), dtype=torch.long, device=dev)
        s = torch.as_tensor(np.ascontiguousarray(stream), dtype=torch.float32, device=dev)
        return nets.Windows(s, zero, at, c["window"])

    wt, wv, ws = win(st, train), win(st, valid), win(se, test)
    lt = torch.as_tensor(yt.astype(np.int64), device=dev)
    lv = torch.as_tensor(yv.astype(np.int64), device=dev)
    ce = torch.nn.functional.cross_entropy
    iv = torch.arange(len(valid), device=dev)
    cfg = nets.TrainConfig(
        epochs=c["epochs"], batch=c["batch"], lr=c["lr"], weight_decay=0.0, patience=c["patience"],
        seed=c["seed"], device=dev.type,
    )  # fmt: skip
    t = time.time()
    fit = nets.train_loop(
        model, cfg, len(train),
        lambda m, k: ce(m(wt(k)), lt[k]),
        lambda m: sum(ce(m(wv(k)), lv[k], reduction="sum").item() for k in iv.split(nets.EVAL_BATCH)) / len(iv),
    )  # fmt: skip
    with torch.no_grad():
        logits = torch.cat(
            [model(ws(k)).cpu() for k in torch.arange(len(test), device=dev).split(nets.EVAL_BATCH)]
        )
        vlog = torch.cat([model(wv(k)).cpu() for k in iv.split(nets.EVAL_BATCH)])
    # Temperature on the validation block: the cheapest fix for overconfident networks.
    temps = np.linspace(0.5, 3, 51)
    losses = [ce(vlog / tt, lv.cpu()).item() for tt in temps]
    temp = float(temps[int(np.argmin(losses))])
    raw = torch.softmax(logits, 1).numpy().astype(float)
    cal = torch.softmax(logits / temp, 1).numpy().astype(float)
    ece_raw = metrics.ece(raw.max(1), raw.argmax(1) == ys)
    return {
        "prob": cal,
        "info": {
            "parameters": nets.count(model), "epochs": fit["epochs"], "temperature": temp,
            "ece_before_temperature": ece_raw, "seconds": round(time.time() - t, 1),
        },
    }  # fmt: skip
