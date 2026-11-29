"""FI-2010 (Ntakaris et al.), decimal-precision variant as distributed with DeepLOB.

Columns are events (every tenth message), rows are features; rows 0-39 are ten levels of
(ask price, ask size, bid price, bid size) and the last five rows are direction labels for horizons
of 10, 20, 30, 50 and 100 messages: 1 up, 2 flat, 3 down. There are no timestamps, and the stocks
are concatenated within each file.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HORIZONS = (10, 20, 30, 50, 100)
TRAIN = "Train_Dst_NoAuction_DecPre_CF_7.txt"
TESTS = tuple(f"Test_Dst_NoAuction_DecPre_CF_{i}.txt" for i in (7, 8, 9))
URL = (
    "https://raw.githubusercontent.com/zcakhaa/"
    "DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip"
)



@dataclass
class Block:
    """One contiguous run of a single stock."""

    book: np.ndarray  # [n, 40] float32
    labels: np.ndarray  # [n, 5] int8, 0 down 1 flat 2 up
    segment: np.ndarray  # [n] int32, changes where the stream is not contiguous


def _segments(book: np.ndarray) -> np.ndarray:
    """Cuts where the mid jumps by more than 3%: a change of stock or of day, not a tick."""
    mid = 0.5 * (book[:, 0] + book[:, 2])
    jump = np.abs(np.diff(mid) / mid[:-1]) > 0.03
    return np.concatenate([[0], np.cumsum(jump)]).astype(np.int32)


def _load_member(z: zipfile.ZipFile, name: str) -> Block:
    keep = [*range(40), *range(144, 149)]
    rows = {}
    with z.open(name) as f:
        for i, line in enumerate(f):
            if i in keep:
                rows[i] = np.array(line.split(), dtype=np.float32)
    book = np.stack([rows[i] for i in range(40)], axis=1)
    labels = np.stack([rows[i] for i in range(144, 149)], axis=1)
    return Block(book, (3 - labels).astype(np.int8), _segments(book))


def prepare(zip_path: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in (TRAIN, *TESTS):
            b = _load_member(z, name)
            stem = name.removesuffix(".txt")
            np.savez_compressed(out / f"{stem}.npz", book=b.book, labels=b.labels, segment=b.segment)


def load(out: Path, name: str) -> Block:
    d = np.load(out / f"{name.removesuffix('.txt')}.npz")
    return Block(d["book"], d["labels"], d["segment"])
