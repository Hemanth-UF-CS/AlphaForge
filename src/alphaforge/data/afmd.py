"""Reading AFMD v1 files (docs/market-data-interface.md) and the Parquet event store."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alphaforge import _core
from alphaforge.data.schema import DEPTH, DTYPES, LEVEL_DTYPES, Events, SchemaError, validate

RECORD = np.dtype(
    [
        ("ts", "<u8"),
        ("seq", "<u8"),
        ("ref", "<u8"),
        ("entry_seq", "<u8"),
        ("price", "<i4"),
        ("size", "<u4"),
        ("old_price", "<i4"),
        ("old_size", "<u4"),
        ("flags", "<u4"),
        ("locate", "<u2"),
        ("type", "u1"),
        ("side", "i1"),
        ("bids", [("price", "<i4"), ("size", "<u4")], (DEPTH,)),
        ("asks", [("price", "<i4"), ("size", "<u4")], (DEPTH,)),
    ]
)
assert RECORD.itemsize == _core.RECORD_SIZE


def read_header(path: Path) -> tuple[dict[int, str], int]:
    """Symbol table and the offset of the first record. Rejects anything not exactly v1."""
    raw = path.read_bytes() if path.stat().st_size < 1 << 16 else None
    with path.open("rb") as f:
        head = raw[:64] if raw is not None else f.read(64)
        if len(head) != 64 or head[:4] != b"AFMD":
            raise SchemaError(f"{path}: not an AFMD file")
        version, depth = np.frombuffer(head, "<u2", 2, 4)
        header_size, record_size, scale, symbols = np.frombuffer(head, "<u4", 4, 8)
        if version != _core.AFMD_VERSION:
            raise SchemaError(f"{path}: AFMD version {version}, this build reads 1")
        if depth != DEPTH or record_size != RECORD.itemsize or scale != 10000 or header_size != 64:
            raise SchemaError(f"{path}: unexpected record layout")
        f.seek(64)
        table = f.read(16 * int(symbols))
    if len(table) != 16 * int(symbols):
        raise SchemaError(f"{path}: truncated symbol table")
    names = {}
    for i in range(int(symbols)):
        row = table[16 * i : 16 * i + 16]
        locate = int.from_bytes(row[:2], "little")
        if locate:
            names[locate] = row[2:10].decode("ascii").rstrip()
    return names, 64 + 16 * int(symbols)


def to_events(rec: np.ndarray) -> Events:
    ev = {k: np.ascontiguousarray(rec[k]).astype(t) for k, t in DTYPES.items()}
    for side in ("bid", "ask"):
        ev[f"{side}_px"] = np.ascontiguousarray(rec[f"{side}s"]["price"]).astype(np.int32)
        ev[f"{side}_sz"] = np.ascontiguousarray(rec[f"{side}s"]["size"]).astype(np.int64)
    return ev


def iter_chunks(path: Path, rows: int = 100_000) -> Iterator[np.ndarray]:
    _, offset = read_header(path)
    if (path.stat().st_size - offset) % RECORD.itemsize:
        raise SchemaError(f"{path}: partial record at end of file")
    with path.open("rb") as f:
        f.seek(offset)
        while len(buf := f.read(rows * RECORD.itemsize)):
            yield np.frombuffer(buf, RECORD)


def read_symbol(path: Path, symbol: str) -> Events:
    names, _ = read_header(path)
    locate = {v: k for k, v in names.items()}[symbol]
    parts = [c[c["locate"] == locate] for c in iter_chunks(path)]
    return to_events(np.concatenate(parts) if parts else np.empty(0, RECORD))


# ---- Parquet store ------------------------------------------------------------------------


def _columns(ev: Events) -> dict[str, np.ndarray]:
    cols = {k: ev[k] for k in DTYPES}
    for k in LEVEL_DTYPES:
        for m in range(DEPTH):
            cols[f"{k}_{m + 1}"] = ev[k][:, m]
    return cols


def to_parquet(afmd: Path, out_dir: Path) -> dict[str, int]:
    """Splits an AFMD file into one Parquet file per symbol without loading it whole."""
    names, _ = read_header(afmd)
    out_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[int, pq.ParquetWriter] = {}
    rows: dict[str, int] = {s: 0 for s in names.values()}
    try:
        for chunk in iter_chunks(afmd):
            for locate in np.unique(chunk["locate"]):
                part = to_events(chunk[chunk["locate"] == locate])
                table = pa.table(_columns(part))
                symbol = names[int(locate)]
                if locate not in writers:
                    writers[locate] = pq.ParquetWriter(
                        out_dir / f"{symbol}.parquet", table.schema, compression="zstd"
                    )
                writers[locate].write_table(table)
                rows[symbol] += table.num_rows
    finally:
        for w in writers.values():
            w.close()
    return rows


def write_parquet(ev: Events, path: Path) -> None:
    validate(ev)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(_columns(ev)), path, compression="zstd")


def read_parquet(path: Path, columns: list[str] | None = None) -> Events:
    t = pq.read_table(path)
    ev = {k: t[k].to_numpy().astype(v, copy=False) for k, v in DTYPES.items()}
    for k, v in LEVEL_DTYPES.items():
        ev[k] = np.column_stack([t[f"{k}_{m + 1}"].to_numpy() for m in range(DEPTH)]).astype(v)
        ev[k] = np.ascontiguousarray(ev[k])
    ev = {k: np.ascontiguousarray(v) for k, v in ev.items()}
    validate(ev)
    return ev


# ---- provenance ---------------------------------------------------------------------------


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def write_manifest(out_dir: Path, source: Path, **extra) -> dict:
    files = sorted(out_dir.glob("*.parquet"))
    manifest = {
        "source": {"file": source.name, "bytes": source.stat().st_size, "sha256": sha256(source)},
        "outputs": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files},
        **extra,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def check_manifest(out_dir: Path) -> dict:
    manifest = json.loads((out_dir / "manifest.json").read_text())
    for name, want in manifest["outputs"].items():
        if sha256(out_dir / name) != want["sha256"]:
            raise SchemaError(f"{out_dir / name}: checksum differs from its manifest")
    return manifest


def schema_report(path: Path) -> dict:
    from dataclasses import asdict

    return asdict(validate(read_parquet(path)))
