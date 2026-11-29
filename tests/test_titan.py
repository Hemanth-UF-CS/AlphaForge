"""Needs `make titan`. The two book builders share no code, so equal bytes is a strong check."""

import subprocess
from pathlib import Path

import pytest

from alphaforge import _core
from alphaforge.data import synthetic

EXPORTER = Path(__file__).parent.parent / "build" / "titan" / "titan_export"
pytestmark = pytest.mark.skipif(not EXPORTER.exists(), reason="titan_export not built")


@pytest.mark.parametrize("seed", range(3))
def test_same_bytes_on_synthetic(tmp_path, seed):
    cfg = synthetic.ZIConfig(events=5000, seed=seed, symbols=("SYNA", "SYNB", "SYNC"))
    synthetic.generate(tmp_path / "s.itch", cfg)
    symbols = ["SYNC", "SYNA", "NONE"]
    _core.convert_itch(str(tmp_path / "s.itch"), str(tmp_path / "n.afmd"), symbols)
    with (tmp_path / "s.itch").open("rb") as f:
        subprocess.run([EXPORTER, tmp_path / "t.afmd", *symbols], stdin=f, check=True)
    assert (tmp_path / "n.afmd").read_bytes() == (tmp_path / "t.afmd").read_bytes()


@pytest.mark.data
@pytest.mark.slow
def test_same_bytes_on_market_data(tmp_path):
    import zlib

    raw = Path("data/raw/itch/20190730.BX_ITCH_50.124mb.gz")
    if not raw.exists():
        pytest.skip("no market data")
    symbols = ["AAPL", "SPY", "GDX"]
    _core.convert_itch(str(raw), str(tmp_path / "n.afmd"), symbols)
    cmd = [EXPORTER, tmp_path / "t.afmd", *symbols]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p, raw.open("rb") as f:
        z = zlib.decompressobj(31)
        while block := f.read(1 << 20):
            p.stdin.write(z.decompress(block))
        p.stdin.close()
    assert p.returncode == 0
    n, t = (tmp_path / "n.afmd").open("rb"), (tmp_path / "t.afmd").open("rb")
    with n, t:
        while True:
            a, b = n.read(1 << 22), t.read(1 << 22)
            assert a == b
            if not a:
                break
