import gzip
import struct

import numpy as np
import pytest

from alphaforge import _core
from alphaforge.data import afmd, fi2010, lobster, schema, synthetic


def python_books(raw: bytes, symbols):
    """Independent reconstruction from bytes: a dict of orders, depth recomputed from scratch."""
    pos, locate, orders, seq = 0, {}, {}, -1
    while pos < len(raw):
        (n,) = struct.unpack_from(">H", raw, pos)
        m = raw[pos + 2 : pos + 2 + n]
        pos += 2 + n
        seq += 1
        kind, loc = m[:1], struct.unpack_from(">H", m, 1)[0]
        if kind == b"R":
            locate[loc] = m[11:19].decode().strip()
        if kind == b"A":
            ref, side, size = struct.unpack_from(">QcI", m, 11)
            (price,) = struct.unpack_from(">I", m, 32)
            orders[ref] = [loc, side, price, size]
        elif kind in (b"E", b"X"):
            ref, size = struct.unpack_from(">QI", m, 11)
            orders[ref][3] -= size
            if orders[ref][3] == 0:
                del orders[ref]
        elif kind == b"D":
            del orders[struct.unpack_from(">Q", m, 11)[0]]
        elif kind == b"U":
            old, new, size, price = struct.unpack_from(">QQII", m, 11)
            o = orders.pop(old)
            orders[new] = [loc, o[1], price, size]
        elif kind != b"H":
            continue
        if locate.get(loc) not in symbols:
            continue
        book = {b"B": {}, b"S": {}}
        for o_loc, side, price, size in orders.values():
            if o_loc == loc:
                book[side][price] = book[side].get(price, 0) + size
        yield seq, locate[loc], book


def test_reader_matches_independent_python(tmp_path):
    cfg = synthetic.ZIConfig(events=700, seconds=60.0, seed=3)
    synthetic.generate(tmp_path / "s.itch", cfg)
    _core.convert_itch(str(tmp_path / "s.itch"), str(tmp_path / "s.afmd"), ["SYNB"])
    ev = afmd.read_symbol(tmp_path / "s.afmd", "SYNB")
    raw = (tmp_path / "s.itch").read_bytes()
    n = 0
    for i, (seq, _, book) in enumerate(python_books(raw, {"SYNB"})):
        assert ev["seq"][i] == seq
        bids = sorted(book[b"B"].items(), reverse=True)[:10]
        asks = sorted(book[b"S"].items())[:10]
        for k, want in (("bid", bids), ("ask", asks)):
            got = [(p, s) for p, s in zip(ev[f"{k}_px"][i], ev[f"{k}_sz"][i]) if p]
            assert got == want
        n += 1
    assert n == len(ev["ts"]) > 700


def test_entry_seq_gives_queue_priority(zi):
    ev = afmd.read_parquet(zi["dir"] / "parquet" / "SYNA.parquet")
    # The feed executes the front of the queue, so the order hit must be the oldest at its price.
    live: dict[int, tuple[int, int, int]] = {}
    checked = 0
    for i in range(len(ev["ts"])):
        kind, ref = chr(ev["type"][i]), int(ev["ref"][i])
        side, price, size = int(ev["side"][i]), int(ev["price"][i]), int(ev["size"][i])
        entry = int(ev["entry_seq"][i])
        if kind in "AU":
            if kind == "U":
                live = {r: v for r, v in live.items() if v[0] != entry}
                entry = int(ev["seq"][i])
            live[ref] = (entry, side * price, size)
        elif kind in "EXD":
            if kind == "E":
                assert entry == min(v[0] for v in live.values() if v[1] == side * price)
                checked += 1
            e, p, s = live[ref]
            assert e == entry
            if s == size:
                del live[ref]
            else:
                live[ref] = (e, p, s - size)
    assert checked > 100


def test_gzip_prefix_is_read_up_to_the_cut(tmp_path):
    synthetic.generate(tmp_path / "s.itch", synthetic.ZIConfig(events=2000))
    raw = (tmp_path / "s.itch").read_bytes()
    z = gzip.compress(raw)
    (tmp_path / "cut.gz").write_bytes(z[: len(z) * 2 // 3])
    a = _core.convert_itch(str(tmp_path / "s.itch"), str(tmp_path / "a.afmd"), ["SYNA"])
    b = _core.convert_itch(str(tmp_path / "cut.gz"), str(tmp_path / "b.afmd"), ["SYNA"])
    assert not a["truncated"] and b["truncated"]
    full, part = (
        afmd.read_symbol(tmp_path / "a.afmd", "SYNA"),
        afmd.read_symbol(tmp_path / "b.afmd", "SYNA"),
    )
    n = len(part["ts"])
    assert 0 < n < len(full["ts"])
    for k in full:
        assert np.array_equal(full[k][:n], part[k])


def test_malformed_messages_are_counted_not_applied(tmp_path):
    good = tmp_path / "s.itch"
    synthetic.generate(good, synthetic.ZIConfig(events=300))
    raw = good.read_bytes()
    bad = raw + struct.pack(">H", 5) + b"A\0\1\0\0"  # short add
    bad += (
        struct.pack(">H", 19)
        + b"D\0\1\0\0"
        + (10**13).to_bytes(6, "big")
        + struct.pack(">Q", 2**60)
    )
    (tmp_path / "bad.itch").write_bytes(bad)
    s = _core.convert_itch(str(tmp_path / "bad.itch"), str(tmp_path / "x.afmd"), ["SYNA"])
    assert s["malformed"] == 1 and s["unknown_order"] == 1 and s["time_regression"] == 1


def test_parquet_round_trip_and_manifest(zi):
    d = zi["dir"]
    direct = afmd.read_symbol(d / "s.afmd", "SYNA")
    stored = afmd.read_parquet(d / "parquet" / "SYNA.parquet")
    for k in direct:
        assert np.array_equal(direct[k], stored[k])
    afmd.write_manifest(d / "parquet", d / "s.itch")
    afmd.check_manifest(d / "parquet")
    p = d / "parquet" / "SYNB.parquet"
    original = p.read_bytes()
    p.write_bytes(original[:-1] + b"x")
    with pytest.raises(schema.SchemaError, match="checksum"):
        afmd.check_manifest(d / "parquet")
    p.write_bytes(original)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda e: e["ts"].__setitem__(100, e["ts"][99] - 1), "backwards"),
        (lambda e: e["seq"].__setitem__(100, e["seq"][99]), "sequence"),
        (lambda e: e["type"].__setitem__(100, 1), "type"),
        (lambda e: e["bid_px"].__setitem__((100, 1), e["bid_px"][100, 0] + 100), "order"),
        (lambda e: e["ask_sz"].__setitem__((100, 0), 0), "disagree"),
        (lambda e: e["size"].__setitem__(100, -1), "negative"),
    ],
)
def test_validate_catches(events, mutate, message):
    bad = {k: v[:150].copy() for k, v in events.items()}
    mutate(bad)
    with pytest.raises(schema.SchemaError, match=message):
        schema.validate(bad)


def test_afmd_rejects_other_versions(tmp_path, zi):
    raw = bytearray((zi["dir"] / "s.afmd").read_bytes()[:4096])
    for pos, value, msg in ((0, 66, "not an AFMD"), (4, 2, "version 2"), (6, 5, "layout")):
        b = bytearray(raw)
        b[pos] = value
        (tmp_path / "x.afmd").write_bytes(b)
        with pytest.raises(schema.SchemaError, match=msg):
            afmd.read_header(tmp_path / "x.afmd")


def test_lobster_format(tmp_path):
    (tmp_path / "m.csv").write_text(
        "34200.017459617,5,0,1,5853300,-1\n34200.189607670,1,11885113,21,5853100,1\n"
        "34200.189607670,1,3911376,20,5853000,-1\n34201.5,4,11885113,21,5853100,1\n"
        "34202.0,3,16113575,18,5853300,-1\n"
    )
    row = "5859400,200,5853300,18,9999999999,0,-9999999999,0\n"
    (tmp_path / "b.csv").write_text(row * 5)
    ev = lobster.load(tmp_path / "m.csv", tmp_path / "b.csv")
    assert bytes(ev["type"]) == b"PAAED"
    assert ev["ts"][1] == 34_200_189_607_670
    assert ev["entry_seq"].tolist() == [0, 2, 3, 2, 0]
    assert ev["ask_px"][0].tolist() == [5859400] + [0] * 9
    assert ev["bid_px"][0, 0] == 5853300 and ev["bid_sz"][0, 1] == 0


def test_fi2010_parsing(tmp_path):
    import zipfile

    rng = np.random.default_rng(0)
    x = rng.random((149, 30)) + 1.0
    x[:40, 15:] *= 2.0  # a new stock starts here
    x[144:] = rng.integers(1, 4, (5, 30))
    with zipfile.ZipFile(tmp_path / "d.zip", "w") as z:
        for name in (fi2010.TRAIN, *fi2010.TESTS):
            z.writestr(name, "\n".join(" ".join(f"{v:.7e}" for v in r) for r in x))
    fi2010.prepare(tmp_path / "d.zip", tmp_path / "o")
    b = fi2010.load(tmp_path / "o", fi2010.TRAIN)
    np.testing.assert_allclose(b.book, x[:40].T, rtol=1e-6)
    assert np.array_equal(b.labels, 3 - x[144:].T)
