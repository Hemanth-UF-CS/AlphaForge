import numpy as np
import pytest

from alphaforge import _core
from alphaforge.data import afmd, schema, synthetic


@pytest.fixture(scope="session")
def zi(tmp_path_factory):
    """Small synthetic day through the whole ITCH -> AFMD -> Parquet path."""
    d = tmp_path_factory.mktemp("zi")
    cfg = synthetic.ZIConfig(events=6_000, seconds=300.0, seed=7, signal=0.6)
    latent = synthetic.generate(d / "s.itch", cfg)
    stats = _core.convert_itch(str(d / "s.itch"), str(d / "s.afmd"), list(cfg.symbols))
    rows = afmd.to_parquet(d / "s.afmd", d / "parquet")
    return {"dir": d, "cfg": cfg, "stats": stats, "rows": rows, "latent": latent["state"]}


@pytest.fixture(scope="session")
def events(zi):
    return afmd.read_parquet(zi["dir"] / "parquet" / "SYNA.parquet")


def random_events(seed: int, n: int = 400, ties: bool = True) -> dict[str, np.ndarray]:
    """Book states unconstrained by any market logic, to reach the corners of the arithmetic:
    missing sides, locked and crossed books, ties, long silences."""
    rng = np.random.default_rng(seed)
    ev = schema.empty(n)
    gaps = rng.choice(
        [0, 1, 50_000_000, 2_000_000_000, 70_000_000_000], n, p=[0.3, 0.3, 0.3, 0.08, 0.02]
    )
    if not ties:
        gaps = np.maximum(gaps, 1)
    ev["ts"][:] = schema.OPEN_NS + np.cumsum(gaps)
    ev["seq"][:] = np.cumsum(rng.integers(1, 5, n))
    ev["entry_seq"][:] = rng.integers(0, np.maximum(ev["seq"], 1))
    ev["type"][:] = rng.choice(np.frombuffer(schema.TYPES, np.uint8), n)
    ev["side"][:] = rng.choice([-1, 1], n)
    ev["size"][:] = rng.integers(1, 2000, n)
    ev["old_size"][:] = rng.integers(1, 2000, n)
    ev["price"][:] = 100 * rng.integers(995, 1006, n)
    ev["old_price"][:] = 100 * rng.integers(995, 1006, n)
    ev["flags"][:] = rng.choice([0, 1], n, p=[0.1, 0.9])
    for i in range(n):
        for side, sign in (("bid", -1), ("ask", 1)):
            k = rng.integers(0, schema.DEPTH + 1) if rng.random() < 0.5 else schema.DEPTH
            first = 1000 + sign * rng.integers(0, 4)
            px = 100 * (
                first + sign * np.cumsum(np.concatenate([[0], rng.integers(1, 3, schema.DEPTH)]))
            )
            ev[f"{side}_px"][i, :k] = px[:k]
            ev[f"{side}_sz"][i, :k] = rng.integers(1, 5000, k)
    return ev
