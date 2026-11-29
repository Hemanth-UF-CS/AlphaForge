"""Python, NumPy, Polars and C++ on identical inputs, with equality checked before timing.

Implementations are timed round-robin, because a fanless laptop slows down as it warms and running
one after the other would charge that to whoever comes last.
"""

from __future__ import annotations

import json
import os
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from alphaforge import _core
from alphaforge.backtest import reference as bt_ref
from alphaforge.data import afmd, synthetic
from alphaforge.data.schema import OPEN_NS, Events, take
from alphaforge.experiments.tracker import Run
from alphaforge.features import reference, sampling, vectorized


def python_streaming(ev: Events) -> np.ndarray:
    """Pure Python done properly: one deque pointer per window, sums updated incrementally."""
    inc = reference.increments(ev)
    ts = ev["ts"].tolist()
    k = len(reference.INCS)
    n_clock = len(reference.CLOCK)
    tails = [0] * (n_clock + len(reference.EVENT))
    sums = [[0] * k for _ in tails]
    out = []
    for i, row in enumerate(inc):
        t = ts[i]
        snap = []
        for w, s in enumerate(sums):
            for j in range(k):
                s[j] += row[j]
            lo = tails[w]
            if w < n_clock:
                edge = t - reference.CLOCK[w]
                while ts[lo] <= edge:
                    old = inc[lo]
                    for j in range(k):
                        s[j] -= old[j]
                    lo += 1
            else:
                while i - lo + 1 > reference.EVENT[w - n_clock]:
                    old = inc[lo]
                    for j in range(k):
                        s[j] -= old[j]
                    lo += 1
            tails[w] = lo
            snap.append(tuple(s))
        out.append(snap)
    return np.array(out, np.int64)


def _round_robin(fns: dict, repeats: dict[str, int]) -> dict[str, list[float]]:
    times: dict[str, list[float]] = {k: [] for k in fns}
    for r in range(max(repeats.values())):
        for k, f in fns.items():
            if r < repeats[k]:
                t = time.perf_counter()
                f()
                times[k].append(time.perf_counter() - t)
    return times


def _row(times: list[float], n: int) -> dict:
    t = np.array(times)
    return {
        "events": n,
        "repeats": len(t),
        "median_s": float(np.median(t)),
        "min_s": float(t.min()),
        "max_s": float(t.max()),
        "events_per_s": float(n / np.median(t)),
    }


IMPL = {
    "python": python_streaming,
    "numpy": vectorized.window_sums,
    "c++ eager": _core.window_sums_eager,
    "c++ running totals": _core.window_sums,
}


def peak_memory(impl: str, path: str) -> dict:
    """Maximum resident set of a fresh process that loads the data and runs one implementation."""
    out = subprocess.run(
        [sys.executable, "-m", "alphaforge.experiments.benchmark", impl, path],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return json.loads(out.strip().splitlines()[-1])


def _child(impl: str, path: str) -> None:
    ev = afmd.read_parquet(Path(path))
    unit = 1 if sys.platform == "darwin" else 1024
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    if impl == "polars":
        vectorized.polars_window_sums(ev)
    elif impl != "load only":
        IMPL[impl](ev)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    print(json.dumps({"after_loading_mb": before / 1e6, "peak_mb": after / 1e6}))


def python_decode(raw: bytes) -> int:
    """Minimal struct-based ITCH walk: frames, types, references and prices, no book."""
    pos, n = 0, 0
    while pos + 2 <= len(raw):
        (size,) = struct.unpack_from(">H", raw, pos)
        kind = raw[pos + 2 : pos + 3]
        if kind == b"A":
            struct.unpack_from(">HH", raw, pos + 3)
            int.from_bytes(raw[pos + 7 : pos + 13], "big")
            struct.unpack_from(">QcI", raw, pos + 13)
            struct.unpack_from(">I", raw, pos + 34)
        pos += 2 + size
        n += 1
    return n


def benchmark() -> Path:
    run = Run(None, "benchmarks")
    tmp = Path("data/tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    real = Path("data/events/dev/IWM.parquet")
    if real.exists():
        run.use_day("dev")
        path, label = real, "IWM, BX 2019-07-30"
    else:
        cfg = synthetic.ZIConfig(events=80_000, seconds=3600)
        synthetic.generate(tmp / "b.itch", cfg)
        _core.convert_itch(str(tmp / "b.itch"), str(tmp / "b.afmd"), list(cfg.symbols))
        afmd.to_parquet(tmp / "b.afmd", tmp / "b")
        path, label = tmp / "b" / "SYNA.parquet", "synthetic"
    ev = afmd.read_parquet(path)
    n = len(ev["ts"])

    # 1. Window sums at every event: 6 windows x 16 integers.
    want = vectorized.window_sums(ev)
    for k in ("c++ eager", "c++ running totals"):
        assert np.array_equal(IMPL[k](ev), want), k
    small = take(ev, slice(0, 6000))
    assert np.array_equal(python_streaming(small), vectorized.window_sums(small))
    fns = {k: (lambda f=f: f(ev)) for k, f in IMPL.items()}
    fns["polars (clock windows only)"] = lambda: vectorized.polars_window_sums(ev)
    reps = {k: (3 if k == "python" else 25) for k in fns}
    t = _round_robin(fns, reps)
    dense = {k: _row(v, n) for k, v in t.items()}

    # 2. The research path: 64 features at sampled rows only.
    rows = sampling.sample_rows(ev, 20_000_000)
    a = _core.features(ev, rows, OPEN_NS)
    np.testing.assert_allclose(a, vectorized.features(ev, rows), rtol=1e-12, atol=1e-12)
    t = _round_robin(
        {
            "numpy": lambda: vectorized.features(ev, rows),
            "c++ eager": lambda: _core.features_eager(ev, rows, OPEN_NS),
            "c++ running totals": lambda: _core.features(ev, rows, OPEN_NS),
        },
        {"numpy": 25, "c++ eager": 25, "c++ running totals": 25},
    )
    sampled = {k: _row(v, n) for k, v in t.items()}

    # 3. Backtest, same fills required.
    idx = rows[: len(rows) // 4]
    mu = np.random.default_rng(0).normal(0, 2, len(idx))
    one = np.ones(len(idx))
    cfg = {"policy": 1, "max_lots": 3, "latency_ns": 1_000_000, "skew": 0.2, "alpha_weight": 0.5}
    x, y = _core.backtest(ev, idx, mu, one, one, cfg), bt_ref.backtest(ev, idx, mu, one, one, cfg)
    assert all(np.array_equal(x["fills"][k], y["fills"][k]) for k in y["fills"])
    m = int(idx[-1]) + 1
    t = _round_robin(
        {
            "python": lambda: bt_ref.backtest(ev, idx, mu, one, one, cfg),
            "c++": lambda: _core.backtest(ev, idx, mu, one, one, cfg),
        },
        {"python": 3, "c++": 25},
    )
    backtest = {k: _row(v, m) for k, v in t.items()}

    # 4. ITCH: the native path decodes, rebuilds books and writes AFMD; the Python one only walks.
    synthetic.generate(tmp / "d.itch", synthetic.ZIConfig(events=100_000, seconds=3600))
    raw = (tmp / "d.itch").read_bytes()
    total = python_decode(raw)
    t = _round_robin(
        {
            "python, framing and adds only": lambda: python_decode(raw),
            "c++, decode + books + write": lambda: _core.convert_itch(
                str(tmp / "d.itch"), str(tmp / "d.afmd"), ["SYNA", "SYNB"]
            ),
        },
        {"python, framing and adds only": 5, "c++, decode + books + write": 10},
    )
    itch = {k: _row(v, total) for k, v in t.items()}

    # 5. Crossing the language boundary: one row per call against one call for all rows.
    sub = take(ev, slice(0, 2000))
    r = np.arange(1500, 1564)
    t = _round_robin(
        {
            "64 calls": lambda: [_core.features(sub, r[k : k + 1], OPEN_NS) for k in range(64)],
            "one call": lambda: _core.features(sub, r, OPEN_NS),
            "empty call": lambda: _core.features(sub, r[:0], OPEN_NS),
        },
        {"64 calls": 200, "one call": 200, "empty call": 200},
    )
    interop = {k: float(np.median(v) * 1e6) for k, v in t.items()}

    memory = {
        k: peak_memory(k, str(path)) for k in ("load only", "numpy", "polars", "c++ running totals")
    }

    native = []
    exe = Path("build/bench/af_bench")
    if exe.exists():
        if real.exists():
            from alphaforge.data import prepare

            src = prepare.raw_itch(prepare.load_config(), "dev")
            _core.convert_itch(str(src), str(tmp / "n.afmd"), ["IWM"])
        else:
            _core.convert_itch(str(tmp / "d.itch"), str(tmp / "n.afmd"), ["SYNA"])
        locate = next(iter(afmd.read_header(tmp / "n.afmd")[0]))
        out = subprocess.run(
            [exe, tmp / "n.afmd", str(locate)], capture_output=True, text=True, check=True
        )
        native = [json.loads(line) for line in out.stdout.splitlines()]

    run.log(
        data=label, events=n, sampled_rows=len(rows), dense_window_sums=dense, sampled_features=sampled,
        backtest=backtest, itch=itch, interop_us=interop, peak_memory=memory, native=native,
        cores=os.cpu_count(),
        speedups={
            "window sums, c++ over python": dense["python"]["median_s"] / dense["c++ running totals"]["median_s"],
            "window sums, c++ over numpy": dense["numpy"]["median_s"] / dense["c++ running totals"]["median_s"],
            "features at samples, c++ over numpy": sampled["numpy"]["median_s"] / sampled["c++ running totals"]["median_s"],
            "features at samples, running totals over eager": sampled["c++ eager"]["median_s"] / sampled["c++ running totals"]["median_s"],
            "backtest, c++ over python": backtest["python"]["median_s"] / backtest["c++"]["median_s"],
        },
    )  # fmt: skip
    return run.save()


if __name__ == "__main__":
    _child(sys.argv[1], sys.argv[2])
