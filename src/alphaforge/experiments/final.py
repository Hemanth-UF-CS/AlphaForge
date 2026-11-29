"""The one evaluation on the held-out day.

Everything is fixed beforehand: models are fit on the development day, policies use the parameters
tuned there (read from results/), symbols and scaling come from there too. Each run is appended to
results/final_ledger.jsonl, and a second run has to be asked for.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from alphaforge.experiments import baselines, latency, mm, panel, policies, tracker
from alphaforge.experiments.baselines import BLOCK_NS, CLIP
from alphaforge.experiments.panel import Scaler
from alphaforge.experiments.tracker import Run
from alphaforge.models import tabular
from alphaforge.validation import bootstrap as bs
from alphaforge.validation import multiple, splits

LEDGER = Path("results/final_ledger.jsonl")


def final(again: bool = False) -> Path:
    if LEDGER.exists() and not again:
        raise SystemExit("the test day has been evaluated already; see results/final.json")
    net_tuned = tracker.load("11_policies")["metrics"]["tuning"]
    tree_tuned = tracker.load("14_policies_trees")["metrics"]["tuning"]
    spreads = tracker.load("12_market_making")["metrics"]["chosen_half_spreads"]
    cfg = tracker.load("11_policies")["config"]
    mm_cfg = tracker.load("12_market_making")["config"]

    run = Run(None, "final")
    LEDGER.parent.mkdir(exist_ok=True)
    with LEDGER.open("a") as f:
        entry = {
            "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "commit": tracker._git("rev-parse", "HEAD"),
        }
        f.write(json.dumps(entry) + "\n")

    run.use_day("dev")
    run.use_day("test")
    dev = panel.load("dev")
    panel.unlock("test")
    test = panel.load("test")
    events = panel.load_events("test")
    assert dev.symbols == test.symbols and dev.names == test.names
    train, valid = splits.holdout(dev.ts, dev.end, 0.15, int(5e9))
    sc = Scaler.fit(dev, train)
    rows = np.arange(len(test))
    xt, xv, xs = sc.x(dev, train), sc.x(dev, valid), sc.x(test, rows)
    yt, yv = (np.clip(sc.y(dev, r), -CLIP, CLIP) for r in (train, valid))
    col = dev.names.index
    preds = {
        "imbalance only": tabular.Ridge(columns=[col("qi1"), col("micro_dev")]),
        "ridge": tabular.Ridge(),
        "boosted trees": tabular.Boosted(),
    }
    out = {n: m.fit(xt, yt, xv, yv).predict(xs) for n, m in preds.items()}

    # Refit per latency, as on the development day.
    trees = np.zeros((len(test), len(test.horizons), len(test.latencies)), np.float32)
    for j in range(len(test.latencies)):
        a, b = (np.clip(sc.y(dev, r, j), -CLIP, CLIP) for r in (train, valid))
        trees[:, :, j] = tabular.Boosted().fit(xt, a, xv, b).predict(xs)
    cfg_l = tracker.load("07_latency")["config"]
    yl, yvl = latency.scaled_labels(dev, sc, train), latency.scaled_labels(dev, sc, valid)
    from alphaforge.models import nets
    from alphaforge.models.calibration import variance_scale

    ens = nets.LatencyEnsemble(
        dev.latencies,
        members=cfg_l["members"],
        cfg=nets.TrainConfig(epochs=cfg_l["epochs"], batch=1024, device="cpu", seed=cfg_l["seed"]),
    ).fit(xt, yl, xv, yvl)
    mu, alea, epi = (np.zeros_like(trees) for _ in range(3))
    for j, lat in enumerate(dev.latencies):
        m, a, e = ens.predict(xv, lat)
        k = variance_scale(yvl[:, :, j], m, a + e)
        m, a, e = ens.predict(xs, lat)
        mu[:, :, j], alea[:, :, j], epi[:, :, j] = m, a * k, e * k
    s = latency.Surface(
        rows, np.zeros(len(rows), int), sc.y_scale[test.sym], latency.scaled_labels(test, sc, rows),
        mu, alea, epi,
    )  # fmt: skip
    out["latency-conditioned net"] = mu[:, :, 0].astype(float)
    o = baselines.OOF(rows, s.fold, sc.y(test, rows), s.scale, out)
    run.log(
        rows=len(test),
        train_rows=len(train),
        blocks=int(bs.block_ids(test.ts, BLOCK_NS).max() + 1),
        scores=baselines.score(test, o, "ridge"),
        per_symbol_trees=baselines.per_symbol_ic(test, o, "boosted trees"),
        surface=[
            {"model": n} | r
            for n, v in (
                ("latency-conditioned net", mu),
                ("boosted trees, refit per latency", trees),
            )
            for r in latency.grid_scores(test, rows, s.y, v)
        ],
        calibration=latency.calibration(test, s),
    )

    base = {"lot": cfg["lot"], "max_lots": cfg["max_lots"], "fee_take": cfg["fee_take"]}
    ref = test.latencies.index(int(cfg["tuning_latency_ns"]))
    table, blocks = [], []
    for source, tuned, m in (("net", net_tuned, mu), ("trees", tree_tuned, trees)):
        q = latency.Surface(s.rows, s.fold, s.scale, s.y, m, s.alea, s.epi)
        sig = policies.make_signals(test, events, q, [0])
        for name, t in tuned.items():
            spec = policies.Spec(name, t["horizon_index"], t["options"], name.startswith("3"))
            for j, lat in enumerate(test.latencies):
                res = policies.replay(sig, spec, j, lat, base)
                table.append(
                    {"forecast": source, "policy": name, "latency_s": lat / 1e9}
                    | policies.portfolio(sig, res)
                )
                blocks.append(policies.block_pnl(sig, res))
                if j == ref:
                    table[-1]["pnl_path"] = np.cumsum(blocks[-1])
    t, adj = multiple.max_t(np.column_stack(blocks), 2000)
    for row, tv, pv in zip(table, t, adj):
        row["t"], row["p_maxt_profit_positive"] = float(tv), float(pv)

    sig = policies.make_signals(test, events, s, [0])
    quotes = []
    for name, r in {
        "symmetric": {"skew": 0.0, "alpha_weight": 0.0},
        "inventory skew": {"skew": mm_cfg["skew"], "alpha_weight": 0.0},
        "skew + forecast": {"skew": mm_cfg["skew"], "alpha_weight": 1.0},
    }.items():
        for queue, label in enumerate(("pessimistic", "exact", "optimistic")):
            opts = {
                "lot": mm_cfg["lot"], "max_lots": mm_cfg["max_lots"], "fee_make": mm_cfg["fee_make"],
                "fee_take": mm_cfg["fee_take"], "half_spread": spreads[name], "queue": queue, **r,
            }  # fmt: skip
            res = mm.run_quotes(sig, 2, ref, int(mm_cfg["latency_ns"]), opts)
            quotes.append({"rule": name, "queue": label} | policies.portfolio(sig, res))
    run.log(policies=table, quoting=quotes, comparisons=len(table))
    return run.save()
