"""LOBSTER message/orderbook CSV pairs.

Nothing is downloaded: LOBSTER's sample page has its own access terms, so get the files there and
point this at them. LOBSTER reports prices in 1e-4 dollars and one row per book-changing event.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from alphaforge.data.schema import CONTINUOUS, DEPTH, Events, SchemaError, empty, validate

_TYPE = {1: "A", 2: "X", 3: "D", 4: "E", 5: "P", 6: "Q", 7: "H"}


def load(message: Path, orderbook: Path) -> Events:
    m = pl.read_csv(message, has_header=False, infer_schema_length=1000)
    b = pl.read_csv(orderbook, has_header=False, infer_schema_length=1000)
    if m.height != b.height:
        raise SchemaError("message and orderbook files differ in length")
    if b.width % 4:
        raise SchemaError("orderbook file needs four columns per level")
    n = m.height
    ev = empty(n)
    # Seconds with up to nine decimals. Float seconds carry about 10 ps at this magnitude.
    ev["ts"][:] = np.rint(m[:, 0].cast(pl.Float64).to_numpy() * 1e9)
    ev["seq"][:] = np.arange(1, n + 1)
    kind = m[:, 1].to_numpy()
    if not np.isin(kind, list(_TYPE)).all():
        raise SchemaError("unknown LOBSTER event type")
    ev["type"][:] = np.array([ord(_TYPE[int(k)]) for k in kind], np.uint8)
    ref = m[:, 2].to_numpy()
    ev["ref"][:] = ref
    ev["size"][:] = np.maximum(m[:, 3].to_numpy(), 0)
    ev["price"][:] = np.maximum(m[:, 4].to_numpy(), 0)
    ev["side"][:] = np.where(np.isin(kind, (1, 2, 3, 4, 5)), m[:, 5].to_numpy(), 0)
    ev["flags"][:] = CONTINUOUS

    entry: dict[int, int] = {}
    for i, (k, r) in enumerate(zip(kind, ref)):
        if k == 1:
            entry[int(r)] = i + 1
        # Orders placed before the file starts are older than everything in it.
        if k in (1, 2, 3, 4):
            ev["entry_seq"][i] = entry.get(int(r), 0)

    book = b.to_numpy()
    for m_ in range(min(DEPTH, b.width // 4)):
        for name, col in (("ask", 4 * m_), ("bid", 4 * m_ + 2)):
            px, sz = book[:, col], book[:, col + 1]
            ok = (np.abs(px) < 9_999_999_999) & (px > 0) & (sz > 0)
            ev[f"{name}_px"][:, m_] = np.where(ok, px, 0)
            ev[f"{name}_sz"][:, m_] = np.where(ok, sz, 0)
    validate(ev)
    return ev
