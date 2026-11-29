"""Cont, Kukanov and Stoikov (2014) and Gould and Bonart (2016) on this data."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from alphaforge.data.schema import OPEN_NS, Events
from alphaforge.experiments import panel
from alphaforge.experiments.tracker import Run
from alphaforge.features import sampling, vectorized
from alphaforge.stats import linear
from alphaforge.validation import bootstrap as bs


def ofi_bars(ev: Events, width_ns: int, start_ns: int) -> dict[str, np.ndarray]:
    """OFI, signed volume, mid change (ticks) and mean touch depth over consecutive intervals."""
    ts = ev["ts"]
    inc = vectorized.increments(ev)
    col = vectorized.IDX
    edges = np.arange(start_ns, ts[-1], width_ns)
    mid = sampling.mid_at(ev, edges)
    k = np.searchsorted(edges, ts, side="left") - 1  # (edge_k, edge_k+1]
    ok = (k >= 0) & (k < len(edges) - 1)
    n = len(edges) - 1

    def total(name):
        return np.bincount(k[ok], inc[ok, col[name]].astype(float), n)

    count = np.bincount(k[ok], (inc[ok, col["depth1"]] > 0).astype(float), n)
    depth = np.divide(total("depth1"), 2 * count, out=np.full(n, np.nan), where=count > 0)
    out = {
        "ofi": total("ofi1"),
        "tv": total("signed_vol"),
        "dp": np.diff(mid) / 100.0,
        "depth": depth,
        "t": edges[:-1],
    }
    good = np.isfinite(out["dp"]) & np.isfinite(out["depth"])
    return {key: v[good] for key, v in out.items()}


def cont_ofi(run: Run) -> None:
    c = run.config
    run.use_day("dev")
    rows, pooled = [], []
    for s, ev in panel.load_events("dev").items():
        b = ofi_bars(ev, int(c["bar_seconds"] * 1e9), OPEN_NS + int(c["skip_seconds"] * 1e9))
        hi = np.quantile(np.abs(b["dp"]), 0.995)
        keep = np.abs(b["dp"]) <= hi
        b = {k: v[keep] for k, v in b.items()}
        lags = int(c["hac_lags"])
        x = b["ofi"] / 100.0  # round lots
        f = linear.ols(x, b["dp"], lags)
        g = linear.ols(b["tv"] / 100.0, b["dp"], lags)
        both = linear.ols(np.column_stack([x, b["tv"] / 100.0]), b["dp"], lags)
        # The predictive counterpart: does this bar's OFI say anything about the next bar?
        nxt = linear.ols(x[:-1], b["dp"][1:], lags)
        rows.append(
            {
                "symbol": s,
                "bars": len(x),
                "beta": f.beta[1],
                "t_ofi": f.t[1],
                "r2_ofi": f.r2,
                "r2_trades": g.r2,
                "r2_both": both.r2,
                "t_trades_given_ofi": both.t[2],
                "depth_lots": float(np.mean(b["depth"]) / 100.0),
                "r2_next": nxt.r2,
                "t_next": nxt.t[1],
            }
        )
        pooled.append(b)
    lb = np.log([r["beta"] for r in rows])
    ld = np.log([r["depth_lots"] for r in rows])
    ok = np.isfinite(lb)
    slope = linear.ols(ld[ok], lb[ok])
    run.log(
        symbols=rows,
        mean_r2_ofi=np.mean([r["r2_ofi"] for r in rows]),
        mean_r2_trades=np.mean([r["r2_trades"] for r in rows]),
        mean_r2_next=np.mean([r["r2_next"] for r in rows]),
        significant_contemporaneous=sum(abs(r["t_ofi"]) > 1.96 for r in rows),
        significant_next=sum(abs(r["t_next"]) > 1.96 for r in rows),
        depth_exponent=-slope.beta[1],
        depth_exponent_se=slope.se[1],
    )


def next_move(ev: Events, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direction of the first mid change after each row and when it happens, 0 if none."""
    b, a = ev["bid_px"][:, 0], ev["ask_px"][:, 0]
    usable = np.flatnonzero((b > 0) & (a > b) & (a - b <= sampling.MAX_SPREAD))
    m = (b[usable].astype(np.int64) + a[usable])
    change = np.flatnonzero(np.diff(m) != 0) + 1  # positions in `usable` where the mid is new
    pos = np.searchsorted(usable, rows)  # rows are usable themselves
    k = np.searchsorted(change, pos, side="right")
    ok = k < len(change)
    direction = np.zeros(len(rows), int)
    when = np.full(len(rows), np.iinfo(np.int64).max)
    c = change[k[ok]]
    direction[ok] = np.sign(m[c] - m[c - 1])
    when[ok] = ev["ts"][usable[c]]
    return direction, when


def queue_imbalance(run: Run) -> None:
    """Gould and Bonart: the sign of the next mid move as a logistic function of queue imbalance,
    one observation per interval between mid changes, at a uniformly random time inside it."""
    c = run.config
    run.use_day("dev")
    rng = np.random.default_rng(c["seed"])
    rows, pooled = [], {"p": [], "y": [], "t": []}
    for s, ev in panel.load_events("dev").items():
        r = sampling.sample_rows(ev, 1)
        d, when = next_move(ev, r)
        keep = (d != 0) & (ev["ts"][r] >= OPEN_NS + int(c["skip_seconds"] * 1e9))
        r, d, when = r[keep], d[keep], when[keep]
        # One random row for every distinct next-move time.
        order = rng.permutation(len(r))
        _, first = np.unique(when[order], return_index=True)
        sel = np.sort(order[first])
        b, a = ev["bid_sz"][r[sel], 0], ev["ask_sz"][r[sel], 0]
        qi = (b - a) / (b + a)
        y = (d[sel] > 0).astype(float)
        t = ev["ts"][r[sel]]
        cut = np.quantile(t, 0.5)
        # Purge the one observation whose outcome falls in the second half.
        tr, te = (t < cut) & (when[sel] < cut), t >= cut
        beta = linear.logistic(qi[tr, None], y[tr])
        p = 1 / (1 + np.exp(-(beta[0] + beta[1] * qi[te])))
        spread = (ev["ask_px"][r[sel], 0] - ev["bid_px"][r[sel], 0]) / 100.0
        rows.append(
            {
                "symbol": s,
                "train": int(tr.sum()),
                "test": int(te.sum()),
                "beta": beta[1],
                "auc": roc_auc_score(y[te], qi[te]),
                "msr": float(np.mean((y[te] - p) ** 2)),
                "median_spread": float(np.median(spread)),
            }
        )
        pooled["p"].append(p)
        pooled["y"].append(y[te])
        pooled["t"].append(t[te])
    p, y, t = (np.concatenate(pooled[k]) for k in ("p", "y", "t"))
    gain = bs.mean(t, 0.25 - (y - p) ** 2, 60_000_000_000)
    edges = np.linspace(0, 1, 11)
    b = np.clip(np.digitize(p, edges) - 1, 0, 9)
    curve = [
        {"p": float(p[b == k].mean()), "y": float(y[b == k].mean()), "n": int((b == k).sum())}
        for k in range(10)
        if (b == k).sum() >= 30
    ]
    run.log(
        symbols=rows,
        mean_auc=np.mean([r["auc"] for r in rows]),
        mean_msr=np.mean([r["msr"] for r in rows]),
        msr_gain_vs_coin=gain.row(),
        calibration=curve,
        auc_spread_rank_corr=float(
            np.corrcoef(
                np.argsort(np.argsort([r["auc"] for r in rows])),
                np.argsort(np.argsort([r["median_spread"] for r in rows])),
            )[0, 1]
        ),
    )
