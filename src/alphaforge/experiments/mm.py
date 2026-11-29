"""Market making: the stylised model on simulated paths, then quoting rules replayed on BX data.
The two are reported separately because nothing carries over automatically: the model's fills are
independent of the price, real ones are not."""

from __future__ import annotations

import numpy as np

from alphaforge import _core
from alphaforge.backtest import analysis
from alphaforge.experiments import panel
from alphaforge.experiments.latency import Surface, oof_path
from alphaforge.experiments.policies import Signals, block_pnl, make_signals, portfolio
from alphaforge.experiments.tracker import Run
from alphaforge.finance import market_making as mm
from alphaforge.validation import bootstrap as bs


def simulated(c: dict) -> dict:
    m = mm.Market()
    steps, paths = c["steps"], c["paths"]
    rows = []
    for gamma in c["gammas"]:
        for name, quote in mm.strategies(gamma, m, steps, cap=30).items():
            r = mm.simulate(m, quote, paths, steps, seed=c["seed"], cap=30)
            pnl = r["pnl"]
            rows.append(
                {
                    "gamma": gamma, "strategy": name, "mean": pnl.mean(), "sd": pnl.std(),
                    "mean_se": pnl.std() / np.sqrt(paths), "q_sd": r["q"].std(),
                    "certainty_equivalent": mm.certainty_equivalent(pnl, gamma),
                    "cvar_95": float(-np.sort(pnl)[: paths // 20].mean()),
                }
            )  # fmt: skip
    # Where the closed-form approximation departs from the exact policy.
    gap = []
    for gamma in c["gammas"]:
        ex = mm.Exact(gamma, m, 30)
        for tau in (0.05, 0.5, 1.0):
            bid, _ = ex.quotes(tau)
            for q in (0, 5, 10):
                gap.append(
                    {"gamma": gamma, "tau": tau, "q": q, "exact_bid": bid[30 + q],
                     "as_bid": float(mm.as_quotes(q, tau, gamma, m)[0])}
                )  # fmt: skip
    return {"strategies": rows, "quote_gap": gap, "parameters": m.__dict__, "paths": paths}


def run_quotes(sig: dict[str, Signals], h: int, j: int, latency: int, opts: dict) -> dict:
    out = {}
    for k, s in sig.items():
        sigma = np.full(len(s.idx), 1.0)
        out[k] = _core.backtest(
            s.ev, s.idx, np.ascontiguousarray(s.mu[:, h, j]), sigma,
            np.zeros(len(s.idx)), {"policy": 1, "latency_ns": int(latency), **opts},
        )  # fmt: skip
    return out


def market_making(run: Run) -> None:
    c = run.config
    run.log(simulated=simulated(c))
    run.use_day("dev")
    p = panel.load("dev")
    events = panel.load_events("dev")
    s = Surface.load(oof_path("dev"))
    tune_sig, sig = make_signals(p, events, s, [0]), make_signals(p, events, s, [1, 2, 3])
    base = {
        "lot": c["lot"],
        "max_lots": c["max_lots"],
        "fee_make": c["fee_make"],
        "fee_take": c["fee_take"],
        "close_at_touch": 1,
    }
    lat = int(c["latency_ns"])
    j, h = p.latencies.index(lat), 2  # five-second forecast

    # Half-spread is tuned per rule on the first block, as for the taking policies.
    rules = {
        "symmetric": {"skew": 0.0, "alpha_weight": 0.0},
        "inventory skew": {"skew": c["skew"], "alpha_weight": 0.0},
        "skew + forecast": {"skew": c["skew"], "alpha_weight": 1.0},
    }
    chosen, table, blocks, tuning = {}, [], {}, []
    for name, r in rules.items():
        tried = []
        for d in c["half_spreads"]:
            res = run_quotes(tune_sig, h, j, lat, {**base, **r, "half_spread": d})
            fills = sum(int(v["fills"]["maker"].sum()) for v in res.values())
            tried.append(
                (fills >= c["min_fills"], sum(v["final_equity"] for v in res.values()), d, fills)
            )
        # Quotes wide enough never to trade would otherwise win whenever quoting loses.
        best = max(tried)[2]
        tuning.append(
            {
                "rule": name,
                "tried": [{"half_spread": q[2], "fills": q[3], "net": q[1] / 1e4} for q in tried],
            }
        )
        chosen[name] = best
        for queue, label in enumerate(("pessimistic", "exact", "optimistic")):
            res = run_quotes(sig, h, j, lat, {**base, **r, "half_spread": best, "queue": queue})
            table.append({"rule": name, "half_spread": best, "queue": label} | portfolio(sig, res))
            blocks[name, label] = block_pnl(sig, res)
    run.log(
        quoting=table,
        chosen_half_spreads=chosen,
        tuning=tuning,
        paired=[
            {"a": a, "b": b, "queue": q,
             "difference": bs.bootstrap((blocks[a, q] - blocks[b, q])[:, None], lambda v: v[..., 0]).row()}
            for q in ("pessimistic", "exact", "optimistic")
            for a, b in (("inventory skew", "symmetric"), ("skew + forecast", "inventory skew"))
        ],
    )  # fmt: skip

    lat_rows = []
    for jj, ll in enumerate(p.latencies):
        for name in ("inventory skew", "skew + forecast"):
            res = run_quotes(sig, h, jj, ll, {**base, **rules[name], "half_spread": chosen[name]})
            r = portfolio(sig, res)
            lat_rows.append(
                {"rule": name, "latency_s": ll / 1e9}
                | {
                    k: r[k]
                    for k in (
                        "net_pnl",
                        "shares",
                        "markout_1s",
                        "markout_10s",
                        "fill_ratio",
                        "net_pnl_ci",
                    )
                }
            )
    run.log(latency=lat_rows)

    # Adverse selection: what the mid does after a maker fill, all symbols together.
    res = run_quotes(
        sig, h, j, lat, {**base, **rules["inventory skew"], "half_spread": chosen["inventory skew"]}
    )
    hs = (10**8, 10**9, 5 * 10**9, 10**10, 3 * 10**10)
    marks, weight = [], []
    for k, r in res.items():
        f = {n: v[r["fills"]["maker"] == 1] for n, v in r["fills"].items()}
        if len(f["ts"]):
            marks.append(analysis.markouts(sig[k].ev, f, hs))
            weight.append(np.abs(f["qty"]))
    mk, w = np.concatenate(marks), np.concatenate(weight).astype(float)
    ok = np.isfinite(mk).all(axis=1)
    run.log(
        markout_curve=[
            {"horizon_s": x / 1e9, "ticks": float((mk[ok, i] * w[ok]).sum() / w[ok].sum())}
            for i, x in enumerate(hs)
        ],
        maker_fills=len(mk),
    )
