"""Three trading policies on the same out-of-fold forecasts, replayed through the order book.

Parameters are chosen on the first walk-forward block and judged on the remaining ones, so neither
the forecasts nor the policy has seen the evaluation period.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from alphaforge import _core
from alphaforge.backtest import analysis
from alphaforge.data.schema import Events
from alphaforge.experiments import panel
from alphaforge.experiments.latency import Surface, oof_path
from alphaforge.experiments.panel import Panel
from alphaforge.experiments.tracker import Run
from alphaforge.validation import bootstrap as bs
from alphaforge.validation import multiple

BLOCK_NS = 60_000_000_000


@dataclass
class Signals:
    """Decision-time inputs of one symbol over one evaluation window, ticks."""

    ev: Events
    idx: np.ndarray
    mu: np.ndarray  # [n, H, L]
    sigma: np.ndarray
    unc: np.ndarray

    @property
    def ts(self) -> np.ndarray:
        return self.ev["ts"][self.idx]


def make_signals(p: Panel, events, s: Surface, folds_in) -> dict[str, Signals]:
    out = {}
    for k, symbol in enumerate(p.symbols):
        m = np.flatnonzero((p.sym[s.rows] == k) & np.isin(s.fold, folds_in))
        m = m[np.argsort(p.row[s.rows[m]])]
        sc = s.scale[m][:, :, None]
        out[symbol] = Signals(
            events[symbol],
            p.row[s.rows[m]].astype(np.int64),
            (s.mu[m] * sc).astype(np.float64),
            (np.sqrt(s.alea[m] + s.epi[m]) * sc).astype(np.float64),
            (np.sqrt(s.epi[m]) * sc).astype(np.float64),
        )
    return out


@dataclass
class Spec:
    """A policy: engine options plus which forecast it looks at."""

    name: str
    horizon: int
    options: dict = field(default_factory=dict)
    latency_aware: bool = False


def base_options(c: dict) -> dict:
    """Marketable orders are immediate-or-cancel at the touch price seen when deciding."""
    return {
        "lot": c["lot"],
        "max_lots": c["max_lots"],
        "fee_take": c["fee_take"],
        "slip_ticks": c["slip_ticks"],
        "close_at_touch": 1,
    }


def replay(sig: dict[str, Signals], spec: Spec, lat_index: int, latency_ns: int, base: dict):
    out = {}
    for symbol, s in sig.items():
        j = lat_index if spec.latency_aware else 0
        cfg = {**base, **spec.options, "latency_ns": int(latency_ns)}
        out[symbol] = _core.backtest(
            s.ev, s.idx,
            np.ascontiguousarray(s.mu[:, spec.horizon, j]),
            np.ascontiguousarray(s.sigma[:, spec.horizon, j]),
            np.ascontiguousarray(s.unc[:, spec.horizon, j]),
            cfg,
        )  # fmt: skip
    return out


def span(sig: dict[str, Signals]) -> tuple[int, int]:
    return min(int(s.ts[0]) for s in sig.values()), max(int(s.ts[-1]) for s in sig.values())


def block_pnl(sig, res) -> np.ndarray:
    t0, t1 = span(sig)
    return sum(analysis.pnl_by_block(res[k], s.ts, t0, t1, BLOCK_NS) for k, s in sig.items())


def portfolio(sig, res) -> dict:
    parts = {k: analysis.summary(sig[k].ev, r) for k, r in res.items()}
    tot = {
        q: float(sum(v[q] for v in parts.values()))
        for q in ("net_pnl", "fees", "shares", "fills", "orders", "turnover", "unliquidated")
    }
    sh = tot["shares"]
    for q in ("shortfall_ticks", "delay_ticks", "spread_paid_ticks", "markout_1s", "markout_10s"):
        tot[q] = float(sum(v.get(q, 0.0) * v["shares"] for v in parts.values()) / sh) if sh else 0.0
    req = sum(r["requested"] for r in res.values())
    sent = sum(np.abs(r["fills"]["qty"])[r["fills"]["decision"] >= 0].sum() for r in res.values())
    tot["fill_ratio"] = float(sent) / req if req else 0.0
    b = block_pnl(sig, res)
    tot["max_drawdown"] = analysis.drawdown(np.cumsum(b))
    # What the same trades would have earned at the mid, free: forecast value before any friction.
    tot["spread_cost"] = tot["spread_paid_ticks"] * sh / 100.0
    tot["pnl_at_arrival_mid"] = tot["net_pnl"] + tot["fees"] + tot["spread_cost"]
    tot["pnl_per_share_cents"] = 100 * tot["net_pnl"] / sh if sh else 0.0
    i = bs.bootstrap(b[:, None], lambda v: v[..., 0], n_draws=2000)
    tot["net_pnl_ci"] = i.row()
    tot["symbols_profitable"] = int(sum(v["net_pnl"] > 0 for v in parts.values()))
    return tot


GRIDS = {
    "1 prediction": [
        ({"threshold": th}, h, False)
        for th, h in product((0.0, 0.25, 0.5, 1.0, 2.0, 3.0), range(5))
    ],
    "2 cost-adjusted": [
        ({"cost_mult": m}, h, False) for m, h in product((0.25, 0.5, 0.75, 1.0, 1.25), range(5))
    ],
    "3 full": [
        ({"cost_mult": m, "unc_mult": u, "risk_aversion": g}, h, True)
        for m, u, g, h in product(
            (0.25, 0.5, 0.75, 1.0, 1.25), (0.0, 0.5, 1.0), (0.0, 0.01, 0.05), range(5)
        )
    ],
}


def tune(sig, lat_index, latency_ns, base) -> tuple[dict[str, Spec], dict]:
    best, trace = {}, {}
    for name, grid in GRIDS.items():
        rows = []
        for opt, h, aware in grid:
            spec = Spec(name, h, opt, aware)
            res = replay(sig, spec, lat_index, latency_ns, base)
            pnl = sum(r["final_equity"] for r in res.values()) / 1e4
            rows.append((pnl, sum(len(r["fills"]["qty"]) for r in res.values()), spec))
        # Among settings that trade at all: never trading always scores exactly zero and would
        # otherwise win by default, hiding what the policy does.
        active = [r for r in rows if r[1] >= 24]
        pick = max(active, key=lambda r: r[0]) if active else max(rows, key=lambda r: r[0])
        best[name] = pick[2]
        trace[name] = {
            "settings_tried": len(rows),
            "best_tuning_pnl": pick[0],
            "tuning_fills": pick[1],
            "options": pick[2].options,
            "horizon_index": pick[2].horizon,
            "share_of_settings_profitable": float(np.mean([r[0] > 0 for r in active]))
            if active
            else 0.0,
        }
    return best, trace


def policies(run: Run) -> None:
    c = run.config
    run.use_day("dev")
    p = panel.load("dev")
    events = panel.load_events("dev")
    s = Surface.load(oof_path("dev"))
    if c["forecast"] == "trees":
        # Means of the boosted trees, uncertainty still from the ensemble.
        d = np.load(oof_path("dev-trees"))
        assert np.array_equal(d["rows"], s.rows)
        s.mu = d["mu"]
    base = base_options(c)
    lat_ns = p.latencies
    ref = lat_ns.index(int(c["tuning_latency_ns"]))
    tuning = make_signals(p, events, s, [0])
    judge = make_signals(p, events, s, [1, 2, 3])
    specs, trace = tune(tuning, ref, lat_ns[ref], base)
    run.log(tuning=trace, evaluation_minutes=(span(judge)[1] - span(judge)[0]) / 6e10)

    table, blocks, labels = [], [], []
    for name, spec in specs.items():
        for j, lat in enumerate(lat_ns):
            res = replay(judge, spec, j, lat, base)
            table.append({"policy": name, "latency_s": lat / 1e9} | portfolio(judge, res))
            blocks.append(block_pnl(judge, res))
            labels.append((name, lat / 1e9))
    t, adj = multiple.max_t(np.column_stack(blocks), 2000)
    for row, tv, pv in zip(table, t, adj):
        row["t"], row["p_maxt_profit_positive"] = float(tv), float(pv)
    run.log(policies=table, comparisons=len(table))

    # Paired differences between policies at the reference latency, block by block.
    at = {n: blocks[labels.index((n, lat_ns[ref] / 1e9))] for n in specs}
    names = list(specs)
    run.log(
        paired=[
            {
                "a": a,
                "b": b,
                "difference": bs.bootstrap((at[a] - at[b])[:, None], lambda v: v[..., 0]).row(),
            }
            for a, b in ((names[1], names[0]), (names[2], names[1]), (names[2], names[0]))
        ],
        pnl_paths={n: np.cumsum(v) for n, v in at.items()},
        per_symbol={
            n: {
                k: analysis.summary(judge[k].ev, r)["net_pnl"]
                for k, r in replay(judge, spec, ref, lat_ns[ref], base).items()
            }
            for n, spec in specs.items()
        },
    )

    # Ablate policy 3: remove one term at a time, everything else as tuned.
    full = specs["3 full"]
    drops = {
        "full": full,
        "no uncertainty": Spec("", full.horizon, {**full.options, "unc_mult": 0.0}, True),
        "no latency awareness": Spec("", full.horizon, full.options, False),
        "no inventory term": Spec("", full.horizon, {**full.options, "risk_aversion": 0.0}, True),
        "no cost term": Spec("", full.horizon, {**full.options, "cost_mult": 0.0}, True),
    }
    # The tuned value may already be zero, so the terms are also switched on at a fixed size.
    adds = {
        "with uncertainty 0.5": Spec("", full.horizon, {**full.options, "unc_mult": 0.5}, True),
        "with inventory 0.05": Spec(
            "", full.horizon, {**full.options, "risk_aversion": 0.05}, True
        ),
    }
    abl = []
    for j in (ref, len(lat_ns) - 2, len(lat_ns) - 1):
        base_b = block_pnl(judge, replay(judge, full, j, lat_ns[j], base))
        for name, spec in {**drops, **adds}.items():
            res = replay(judge, spec, j, lat_ns[j], base)
            b = block_pnl(judge, res)
            abl.append(
                {"variant": name, "latency_s": lat_ns[j] / 1e9}
                | {k: v for k, v in portfolio(judge, res).items() if k != "net_pnl_ci"}
                | {"change": bs.bootstrap((b - base_b)[:, None], lambda v: v[..., 0]).row()}
            )
    run.log(ablation=abl)

    # Assumption sweep: what would have to be true for this to make money?
    sweep = []
    for label, extra in {
        "base": {},
        "no fees": {"fee_take": 0},
        "two ticks of slippage allowed": {"slip_ticks": 2},
        "unprotected market orders": {"slip_ticks": -1},
        "one lot": {"max_lots": 1},
        "ten lots": {"max_lots": 10},
    }.items():
        for name, spec in specs.items():
            res = replay(judge, spec, ref, lat_ns[ref], {**base, **extra})
            r = portfolio(judge, res)
            sweep.append(
                {"assumption": label, "policy": name}
                | {k: r[k] for k in ("net_pnl", "fees", "shares", "fill_ratio", "pnl_at_arrival_mid",
                                     "spread_cost", "net_pnl_ci")}
            )  # fmt: skip
    run.log(assumptions=sweep)

    # Break-even: scale the spread and fees paid by a factor and find where each policy crosses zero.
    run.log(
        break_even=[
            {
                "policy": r["policy"], "latency_s": r["latency_s"],
                # Share of actual friction the forecast value would cover.
                "friction_covered": r["pnl_at_arrival_mid"] / (r["fees"] + r["spread_cost"])
                if r["fees"] + r["spread_cost"] > 0 else None,
            }
            for r in table
        ]
    )  # fmt: skip

    # A coin-flip trader with the same machinery measures the cost of trading alone.
    rng = np.random.default_rng(c["seed"])
    rnd = []
    one = specs["1 prediction"]
    for _ in range(c["random_repeats"]):
        fake = {
            k: Signals(v.ev, v.idx, np.roll(v.mu, int(rng.integers(len(v.idx) // 8, len(v.idx))), axis=0)
                       * rng.choice([-1, 1]), v.sigma, v.unc)
            for k, v in judge.items()
        }  # fmt: skip
        res = replay(fake, one, ref, lat_ns[ref], base)
        q = portfolio(fake, res)
        rnd.append([q["net_pnl"], q["shares"], q["pnl_at_arrival_mid"]])
    rnd = np.array(rnd)
    run.log(
        random_signal={
            "repeats": len(rnd), "net_pnl_mean": rnd[:, 0].mean(), "net_pnl_sd": rnd[:, 0].std(),
            "pnl_at_arrival_mid_mean": rnd[:, 2].mean(), "pnl_at_arrival_mid_sd": rnd[:, 2].std(),
            "shares_mean": rnd[:, 1].mean(),
        }
    )  # fmt: skip
