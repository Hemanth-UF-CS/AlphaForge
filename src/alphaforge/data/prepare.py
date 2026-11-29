"""Fetching, converting and checking the market data."""

from __future__ import annotations

import json
import tomllib
import urllib.request
from pathlib import Path

from alphaforge import _core
from alphaforge.data import afmd, fi2010
from alphaforge.data.schema import OPEN_NS

MAX_DOWNLOAD = 250_000_000
CLOSE_NS = 57_600_000_000_000


def load_config(path: Path = Path("configs/data.toml")) -> dict:
    return tomllib.loads(path.read_text())


def raw_itch(cfg: dict, day: str, root: Path = Path("data")) -> Path:
    mib = cfg["itch"]["prefix_bytes"] >> 20
    return root / "raw" / "itch" / f"{cfg['itch']['days'][day]['date']}.BX_ITCH_50.{mib}mb.gz"


def _download(url: str, out: Path, limit: int, byte_range: int | None = None) -> None:
    if limit > MAX_DOWNLOAD:
        raise ValueError(f"{limit} bytes is over the {MAX_DOWNLOAD} limit; raise it deliberately")
    out.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Range": f"bytes=0-{byte_range - 1}"} if byte_range else {}
    part = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        if byte_range and r.status != 206:
            raise RuntimeError("server ignored the byte range; refusing a full-day download")
        got = 0
        with part.open("wb") as f:
            while block := r.read(1 << 20):
                got += len(block)
                if got > limit:
                    raise RuntimeError(f"{url}: more than {limit} bytes")
                f.write(block)
    part.rename(out)


def fetch(root: Path = Path("data")) -> None:
    cfg = load_config()
    size = cfg["itch"]["prefix_bytes"]
    if size * len(cfg["itch"]["days"]) > MAX_DOWNLOAD * 1.05:
        raise ValueError("configured ITCH prefixes add up to more than the download limit")
    jobs = [
        (cfg["itch"]["base_url"] + f"{d['date']}.BX_ITCH_50.gz", raw_itch(cfg, k, root), size, size, d)
        for k, d in cfg["itch"]["days"].items()
    ]
    jobs.append((fi2010.URL, root / "raw" / "fi2010" / "data.zip", 80_000_000, None, cfg["fi2010"]))
    for url, out, limit, rng, entry in jobs:
        if not out.exists():
            print(f"fetching {out.name}")
            _download(url, out, limit, rng)
        got = afmd.sha256(out)
        if entry["sha256"] and got != entry["sha256"]:
            raise RuntimeError(f"{out}: sha256 {got} differs from configs/data.toml")


def select_universe(cfg: dict, root: Path = Path("data")) -> list[str]:
    rows, _ = _core.scan_itch(str(raw_itch(cfg, "dev", root)), OPEN_NS, CLOSE_NS)
    eligible = [r[0] for r in rows if r[2] >= cfg["itch"]["min_executions"]]
    return eligible[: cfg["itch"]["universe_size"]]


def prepare_itch(day: str, root: Path = Path("data")) -> dict:
    cfg = load_config()
    raw = raw_itch(cfg, day, root)
    symbols = cfg["itch"]["symbols"]
    if day == "dev" and sorted(select_universe(cfg, root)) != sorted(symbols):
        raise RuntimeError("configured symbols are not what the universe rule selects")
    out = root / "events" / day
    tmp = root / "tmp" / f"{day}.afmd"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    stats = _core.convert_itch(str(raw), str(tmp), symbols)
    for k in ("malformed", "unknown_order", "over_reduction", "duplicate_ref", "time_regression"):
        if stats[k]:
            raise RuntimeError(f"{raw.name}: {stats[k]} x {k}")
    rows = afmd.to_parquet(tmp, out)
    tmp.unlink()
    quality = {s: afmd.schema_report(out / f"{s}.parquet") for s in symbols}
    return afmd.write_manifest(
        out, raw, reader=stats, rows=rows, quality=quality, date=cfg["itch"]["days"][day]["date"]
    )


def prepare_fi2010(root: Path = Path("data")) -> None:
    out = root / "fi2010"
    z = root / "raw" / "fi2010" / "data.zip"
    fi2010.prepare(z, out)
    (out / "manifest.json").write_text(json.dumps({"source": afmd.sha256(z)}) + "\n")


def describe(root: Path = Path("data"), day: str = "dev") -> str:
    """Descriptive statistics straight from Parquet, development day only by default."""
    import duckdb

    return duckdb.sql(f"""
        with e as (
          select regexp_extract(filename, '([A-Z]+)\\.parquet$', 1) as symbol, *
          from read_parquet('{root}/events/{day}/*.parquet', filename = true)
          where ts >= {OPEN_NS} and flags & 1 = 1
        )
        select symbol, count(*) as events,
          sum((type = 69 or type = 67)::int) as executions,
          sum(case when type in (69, 67) then size else 0 end)::bigint as shares,
          round(avg(case when bid_px_1 > 0 and ask_px_1 > bid_px_1
                    then (ask_px_1 - bid_px_1) / 100.0 end), 2) as spread_ticks,
          median(bid_sz_1 + ask_sz_1)::bigint as touch_depth,
          round(avg(bid_px_1) / 1e4, 2) as price,
          round((max(ts) - min(ts)) / 6e10, 1) as minutes
        from e group by 1 order by 2 desc
    """).pl()
