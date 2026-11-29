"""Observations of one day: features, labels over every horizon and latency, and their timing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphaforge import _core
from alphaforge.data import afmd
from alphaforge.data.schema import OPEN_NS, Events
from alphaforge.features import sampling
from alphaforge.validation import leakage

HORIZONS_NS = tuple(int(h * 1e9) for h in (0.5, 1, 5, 10, 30, 60))
LATENCIES_NS = (0, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000)
MIN_GAP_NS = 20_000_000
MAX_SPAN = HORIZONS_NS[-1] + LATENCIES_NS[-1]


@dataclass
class Panel:
    symbols: list[str]
    names: list[str]
    x: np.ndarray  # [n, features] float32
    y: np.ndarray  # [n, horizons, latencies] float32, ticks
    ts: np.ndarray
    sym: np.ndarray
    row: np.ndarray  # event index within the symbol's day
    horizons: tuple[int, ...] = HORIZONS_NS
    latencies: tuple[int, ...] = LATENCIES_NS

    @property
    def end(self) -> np.ndarray:
        """When the last label of each row resolves, the widest horizon at the widest latency."""
        return self.ts + self.horizons[-1] + self.latencies[-1]

    def __len__(self) -> int:
        return len(self.ts)

    def subset(self, mask: np.ndarray) -> Panel:
        return Panel(
            self.symbols,
            self.names,
            *(a[mask] for a in (self.x, self.y, self.ts, self.sym, self.row)),
            self.horizons,
            self.latencies,
        )


def build(events: dict[str, Events]) -> Panel:
    """Rows are ordered by symbol, then time."""
    parts = []
    for k, (symbol, ev) in enumerate(events.items()):
        rows = sampling.sample_rows(ev, MIN_GAP_NS)
        y = np.stack(
            [sampling.forward_returns(ev, rows, HORIZONS_NS, lat) for lat in LATENCIES_NS], axis=2
        )
        ok = np.isfinite(y).all(axis=(1, 2))
        rows, y = rows[ok], y[ok]
        if len(rows) == 0:
            raise ValueError(f"{symbol}: no usable rows")
        x = _core.features(ev, rows, OPEN_NS)
        ts = ev["ts"][rows]
        for lat in LATENCIES_NS:
            leakage.check_labels_are_future(ts, ts + lat, ts + lat + HORIZONS_NS[0])
        parts.append((x, y, ts, np.full(len(rows), k, np.int16), rows))
    x, y, ts, sym, row = (np.concatenate(c) for c in zip(*parts))
    return Panel(
        list(events),
        _core.feature_names(),
        x.astype(np.float32),
        y.astype(np.float32),
        ts,
        sym,
        row,
    )


class Locked(RuntimeError):
    pass


_unlocked: set[str] = set()


def unlock(day: str) -> None:
    """Called by the final evaluation, and by nothing else."""
    _unlocked.add(day)


def _check_lock(day: str) -> None:
    if day == "test" and day not in _unlocked:
        raise Locked("the test day is only read by `make final`")


def load_events(day: str, root: Path = Path("data")) -> dict[str, Events]:
    _check_lock(day)
    d = root / "events" / day
    manifest = afmd.check_manifest(d)
    return {s: afmd.read_parquet(d / f"{s}.parquet") for s in sorted(manifest["rows"])}


def _key(day: str, root: Path) -> str:
    """Anything that could change the panel: the data, this module and the native code."""
    h = hashlib.sha256((root / "events" / day / "manifest.json").read_bytes())
    here = Path(__file__).parent
    for f in (here / "panel.py", here.parent / "features" / "sampling.py"):
        h.update(f.read_bytes())
    h.update(Path(_core.__file__).read_bytes())
    return h.hexdigest()[:16]


def load(day: str = "dev", root: Path = Path("data")) -> Panel:
    _check_lock(day)
    path = root / "cache" / f"panel-{day}-{_key(day, root)}.npz"
    if not path.exists():
        p = build(load_events(day, root))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path, x=p.x, y=p.y, ts=p.ts, sym=p.sym, row=p.row, meta=json.dumps([p.symbols, p.names])
        )
    d = np.load(path)
    symbols, names = json.loads(str(d["meta"]))
    return Panel(symbols, names, d["x"], d["y"], d["ts"], d["sym"], d["row"])


@dataclass
class Scaler:
    """Per-symbol winsorising and standardising, fit on the given rows only."""

    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    y_scale: np.ndarray  # [symbols, horizons], std of winsorised zero-latency labels

    @staticmethod
    def fit(p: Panel, rows: np.ndarray, q: float = 0.005) -> Scaler:
        s, f, h = len(p.symbols), p.x.shape[1], len(p.horizons)
        lo, hi, mean = np.zeros((s, f)), np.zeros((s, f)), np.zeros((s, f))
        std, ys = np.ones((s, f)), np.ones((s, h))
        for k in range(s):
            r = rows[p.sym[rows] == k]
            if len(r) == 0:
                continue
            lo[k], hi[k] = np.quantile(p.x[r], [q, 1 - q], axis=0)
            c = np.clip(p.x[r], lo[k], hi[k])
            mean[k] = c.mean(axis=0)
            std[k] = np.where(c.std(axis=0) > 1e-9, c.std(axis=0), 1.0)
            y = p.y[r, :, 0]
            a, b = np.quantile(y, [q, 1 - q], axis=0)
            v = np.clip(y, a, b).std(axis=0)
            ys[k] = np.where(v > 1e-9, v, 1.0)
        return Scaler(lo, hi, mean, std, ys)

    def x(self, p: Panel, rows: np.ndarray) -> np.ndarray:
        s = p.sym[rows]
        return ((np.clip(p.x[rows], self.lo[s], self.hi[s]) - self.mean[s]) / self.std[s]).astype(
            np.float32
        )

    def y(self, p: Panel, rows: np.ndarray, latency: int = 0) -> np.ndarray:
        return (p.y[rows, :, latency] / self.y_scale[p.sym[rows]]).astype(np.float32)
