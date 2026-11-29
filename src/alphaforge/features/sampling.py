"""Which rows become observations, and what they are asked to predict."""

from __future__ import annotations

import numpy as np

from alphaforge.data.schema import CONTINUOUS, OPEN_NS, Events, mid2

# A secondary venue's book empties on one side now and then, leaving a stub quote whose midpoint
# says nothing about value. Books wider than this are not used as a reference price.
MAX_SPREAD = 2000  # 1e-4 dollars


def sample_rows(
    ev: Events,
    min_gap_ns: int,
    start_ns: int = OPEN_NS + 60_000_000_000,
    end_ns: int | None = None,
    max_spread: int = MAX_SPREAD,
) -> np.ndarray:
    """Rows after which a decision could be taken: the touch just changed, the book is two-sided
    and uncrossed in continuous trading, and the previous sample is at least `min_gap_ns` old.

    Only the last row of a timestamp qualifies, since a consumer sees the burst as a whole. The
    rule uses the next row's timestamp for that and nothing else from the future.
    """
    ts = ev["ts"]
    b, a = ev["bid_px"][:, 0], ev["ask_px"][:, 0]
    ok = (b > 0) & (a > b) & (a - b <= max_spread) & ((ev["flags"] & CONTINUOUS) != 0)
    touch = np.stack([b, a, ev["bid_sz"][:, 0], ev["ask_sz"][:, 0]], axis=1).astype(np.int64)
    changed = np.ones(len(ts), bool)
    changed[1:] = (touch[1:] != touch[:-1]).any(axis=1)
    last_in_ts = np.ones(len(ts), bool)
    last_in_ts[:-1] = ts[1:] != ts[:-1]
    # A change earlier in the burst counts for the burst's last row.
    group = np.cumsum(np.concatenate([[True], ts[1:] != ts[:-1]])) - 1
    group_changed = np.zeros(group[-1] + 1 if len(group) else 0, bool)
    np.logical_or.at(group_changed, group, changed)
    ok &= last_in_ts & group_changed[group] & (ts >= start_ns)
    if end_ns is not None:
        ok &= ts < end_ns
    rows = np.flatnonzero(ok)
    keep, last = [], -(1 << 62)
    for r, t in zip(rows.tolist(), ts[rows].tolist()):
        if t - last >= min_gap_ns:
            keep.append(r)
            last = t
    return np.array(keep, np.int64)


def mid_at(ev: Events, when: np.ndarray, max_spread: int = MAX_SPREAD) -> np.ndarray:
    """Mid (1e-4 dollars) from the last usable book at or before each time, nan before the first
    and nan past the end of the data, where the future is unknown rather than unchanged."""
    m2 = mid2(ev)
    valid = np.flatnonzero((m2 > 0) & (ev["ask_px"][:, 0] - ev["bid_px"][:, 0] <= max_spread))
    pos = np.searchsorted(ev["ts"][valid], when, side="right") - 1
    out = np.full(len(when), np.nan)
    good = (pos >= 0) & (when <= ev["ts"][-1])
    out[good] = m2[valid[pos[good]]] / 2.0
    return out


def forward_returns(
    ev: Events, rows: np.ndarray, horizons_ns, latency_ns: int = 0, tick: float = 100.0
) -> np.ndarray:
    """y[k, j] = mid(t + L + h_j) - mid(t + L) in ticks, [len(rows), len(horizons)]."""
    t0 = ev["ts"][rows] + latency_ns
    base = mid_at(ev, t0)
    return np.stack([(mid_at(ev, t0 + h) - base) / tick for h in horizons_ns], axis=1)
