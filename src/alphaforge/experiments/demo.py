"""Everything end to end on generated data, in under a minute and without downloads."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from alphaforge import _core
from alphaforge.backtest import analysis
from alphaforge.data import afmd, synthetic
from alphaforge.experiments import baselines, panel
from alphaforge.features import sampling
from alphaforge.models import tabular
from alphaforge.validation import leakage


def demo() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        cfg = synthetic.ZIConfig(events=50_000, seconds=1800.0, seed=4, signal=0.8, signal_tau=30.0)
        synthetic.generate(d / "s.itch", cfg)
        stats = _core.convert_itch(str(d / "s.itch"), str(d / "s.afmd"), list(cfg.symbols))
        afmd.to_parquet(d / "s.afmd", d / "p")
        events = {s: afmd.read_parquet(d / "p" / f"{s}.parquet") for s in cfg.symbols}
    print(f"1 data      {stats['messages']} ITCH messages, {stats['records']} events, 0 malformed")
    p = panel.build(events)
    ev = events[p.symbols[0]]
    rows = sampling.sample_rows(ev, panel.MIN_GAP_NS)
    leakage.check_truncation(lambda e, r: _core.features(e, r, 34_200_000_000_000), ev, rows)
    print(f"2 features  {len(p)} rows x {len(p.names)}, causality check passed")
    fs = baselines.folds(p, {"folds": 3})
    o = baselines.walk_forward(
        p, {"zero": tabular.Zero, "ridge": tabular.Ridge, "boosted trees": tabular.Boosted}, fs
    )
    print("3 models    out-of-fold IC, 95% block-bootstrap interval")
    for r in baselines.score(p, o, draws=500):
        if r["model"] != "zero" and r["horizon_s"] in (1.0, 10.0):
            i = r["ic"]
            print(f"            {r['model']:14s} {r['horizon_s']:4.0f} s  {i['estimate']:+.3f}"
                  f"  [{i['lo']:+.3f}, {i['hi']:+.3f}]")  # fmt: skip
    print("4 replay    ridge forecast of 10 s, $0.003 a share, 1 ms latency")
    for label, opts in (
        ("trade on sign", {}),
        ("charge the round trip", {"cost_mult": 1.0}),
    ):
        net = shares = 0.0
        for k, s in enumerate(p.symbols):
            m = np.flatnonzero(p.sym[o.rows] == k)
            m = m[np.argsort(p.row[o.rows[m]])]
            mu = np.ascontiguousarray(o.pred["ridge"][m, 3] * o.scale[m, 3]).astype(float)
            one = np.ones(len(m))
            res = _core.backtest(
                events[s], p.row[o.rows[m]].astype(np.int64), mu, one, one,
                {"latency_ns": 1_000_000, "fee_take": 30, "max_lots": 1, **opts},
            )  # fmt: skip
            q = analysis.summary(events[s], res)
            net += q["net_pnl"]
            shares += q["shares"]
        print(f"            {label:22s} net {net:+10.2f} USD on {shares:8.0f} shares")
