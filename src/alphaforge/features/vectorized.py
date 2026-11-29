"""The same features with NumPy: running totals, binary search for window starts, differences."""

from __future__ import annotations

import numpy as np

from alphaforge.data.schema import DEPTH, OPEN_NS, Events
from alphaforge.features.reference import CLOCK, EVENT, INCS

TICK = 100.0
IDX = {k: j for j, k in enumerate(INCS)}


def increments(ev: Events) -> np.ndarray:
    n = len(ev["ts"])
    out = np.zeros((n, len(INCS)), np.int64)
    inf = np.iinfo(np.int32).max
    for m in range(5):
        pb, qb = ev["bid_px"][:, m], ev["bid_sz"][:, m]
        pa = np.where(ev["ask_px"][:, m] == 0, inf, ev["ask_px"][:, m])
        qa = ev["ask_sz"][:, m]
        out[1:, m] = (
            (pb[1:] >= pb[:-1]) * qb[1:]
            - (pb[1:] <= pb[:-1]) * qb[:-1]
            - (pa[1:] <= pa[:-1]) * qa[1:]
            + (pa[1:] >= pa[:-1]) * qa[:-1]
        )
    t, side, size, old = ev["type"], ev["side"].astype(np.int64), ev["size"], ev["old_size"]
    add, upd = t == ord("A"), t == ord("U")
    cxl = (t == ord("X")) | (t == ord("D"))
    exe = (t == ord("E")) | (t == ord("C"))
    out[:, IDX["signed_vol"]] = np.where(exe, -side * size, 0)
    out[:, IDX["trade_vol"]] = np.where(exe | (t == ord("P")), size, 0)
    out[:, IDX["add_vol"]] = np.where(add | upd, size, 0)
    out[:, IDX["cancel_vol"]] = np.where(cxl, size, np.where(upd, old, 0))
    out[:, IDX["cancel_skew"]] = np.where(cxl, side * size, np.where(upd, side * old, 0))
    bp, ap = ev["bid_px"][:, 0].astype(np.int64), ev["ask_px"][:, 0].astype(np.int64)
    two = (bp > 0) & (ap > 0)
    mid2 = np.where(two, bp + ap, 0)
    # Last valid mid carried over one-sided stretches.
    last = np.maximum.accumulate(np.where(two, np.arange(n), -1))
    prev = np.concatenate([[-1], last[:-1]])
    d = np.where(two & (prev >= 0), mid2 - mid2[np.maximum(prev, 0)], 0)
    out[:, IDX["dmid"]] = d
    out[:, IDX["dmid2"]] = d * d
    out[:, IDX["dmid_ofi"]] = d * out[:, 0]
    out[:, IDX["ofi_sq"]] = out[:, 0] ** 2
    out[:, IDX["depth1"]] = np.where(two, ev["bid_sz"][:, 0] + ev["ask_sz"][:, 0], 0)
    out[:, IDX["count"]] = 1
    return out


def starts(ts: np.ndarray) -> list[np.ndarray]:
    """First row of each row's window. Rows are event-ordered, so ties never look forward."""
    n = len(ts)
    s = [np.searchsorted(ts, ts - w, side="right") for w in CLOCK]
    s += [np.maximum(0, np.arange(n) - k + 1) for k in EVENT]
    return s


def window_sums(ev: Events, rows: np.ndarray | None = None) -> np.ndarray:
    inc = increments(ev)
    n = len(inc)
    total = np.concatenate([np.zeros((1, len(INCS)), np.int64), np.cumsum(inc, axis=0)])
    rows = np.arange(n) if rows is None else rows
    return np.stack([total[rows + 1] - total[s[rows]] for s in starts(ev["ts"])], axis=1)


def _ratio(a, b):
    return np.divide(
        a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b))), where=b != 0
    )


def features(ev: Events, rows: np.ndarray, open_ts: int = OPEN_NS) -> np.ndarray:
    ws = window_sums(ev, rows).astype(np.float64)
    bp, ap = ev["bid_px"][rows, 0].astype(float), ev["ask_px"][rows, 0].astype(float)
    cb = np.cumsum(ev["bid_sz"][rows], axis=1).astype(float)
    ca = np.cumsum(ev["ask_sz"][rows], axis=1).astype(float)
    ts = ev["ts"]
    gap = np.where(rows > 0, ts[rows] - ts[np.maximum(rows - 1, 0)], 0)
    cols = [(ap - bp) / TICK]
    cols += [_ratio(cb[:, m] - ca[:, m], cb[:, m] + ca[:, m]) for m in (0, 2, 4, DEPTH - 1)]
    cols.append(cols[1] * 0.5 * (ap - bp) / TICK)
    cols += [np.log1p(cb[:, 0] + ca[:, 0]), np.log1p(cb[:, 4] + ca[:, 4])]
    cols.append(np.log10(1.0 + gap))
    cols.append((ts[rows] - open_ts) / 6e10)
    for k in range(ws.shape[1]):
        f = {name: ws[:, k, j] for j, name in enumerate(INCS)}
        depth = _ratio(f["depth1"], f["count"])
        cols.append(_ratio(f["ofi1"], depth))
        cols.append(_ratio(sum(f[f"ofi{m}"] for m in range(1, 6)), 5.0 * depth))
        cols.append(_ratio(f["signed_vol"], depth))
        cols.append(f["dmid"] / (2 * TICK))
        if k >= len(CLOCK):
            continue
        cols.append(np.sqrt(f["dmid2"]) / (2 * TICK))
        cols.append(np.log1p(f["trade_vol"]))
        cols.append(np.log1p(f["count"]))
        cols.append(_ratio(f["cancel_vol"], f["add_vol"] + f["cancel_vol"]))
        cols.append(_ratio(f["cancel_skew"], f["cancel_vol"]))
        if k >= 2:
            cols.append(_ratio(f["dmid_ofi"], f["ofi_sq"]) * 100.0 / (2 * TICK))
        if k in (1, 2):
            cols += [_ratio(f[f"ofi{m}"], depth) for m in range(2, 6)]
    return np.column_stack(cols)


def polars_window_sums(ev: Events) -> np.ndarray:
    """Clock windows through polars' rolling expressions, for the benchmark. Rolling by time takes
    in every row of a timestamp, later ones too, so this matches the rest only on the last row of
    each timestamp."""
    import polars as pl

    df = pl.DataFrame(increments(ev), schema=list(INCS)).with_columns(
        ts=pl.Series(ev["ts"]).cast(pl.Datetime("ns"))
    )
    parts = [
        df.select(
            pl.col(list(INCS)).rolling_sum_by("ts", window_size=f"{w}ns", closed="right")
        ).to_numpy()
        for w in CLOCK
    ]
    return np.stack(parts, axis=1)
