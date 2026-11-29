import numpy as np
import pytest
from conftest import random_events
from hypothesis import given, settings
from hypothesis import strategies as st

from alphaforge import _core
from alphaforge.backtest import analysis, reference
from alphaforge.data import schema
from alphaforge.features import sampling


def compare(ev, idx, mu, sigma, unc, cfg):
    a = _core.backtest(ev, idx, mu, sigma, unc, cfg)
    b = reference.backtest(ev, idx, mu, sigma, unc, cfg)
    for k in b:
        if k == "fills":
            for c in b[k]:
                assert np.array_equal(a[k][c], b[k][c]), c
        elif isinstance(b[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), k
        else:
            assert a[k] == b[k], k
    return a


configs = st.fixed_dictionaries(
    {
        "latency_ns": st.sampled_from([0, 1, 1_000_000, 100_000_000]),
        "fee_take": st.sampled_from([0, 30, -10]),
        "fee_make": st.sampled_from([0, -20, 15]),
        "lot": st.sampled_from([1, 100, 2500]),
        "max_lots": st.integers(0, 4),
        "policy": st.sampled_from([0, 1]),
        "queue": st.sampled_from([0, 1, 2]),
        "threshold": st.sampled_from([0.0, 0.5]),
        "cost_mult": st.sampled_from([0.0, 1.0, 0.25]),
        "unc_mult": st.sampled_from([0.0, 0.5]),
        "risk_aversion": st.sampled_from([0.0, 0.125]),
        "slip_ticks": st.sampled_from([-1, 0, 2]),
        "half_spread": st.sampled_from([0.5, 1.0, 2.5]),
        "skew": st.sampled_from([0.0, 0.25]),
        "alpha_weight": st.sampled_from([0.0, 1.0]),
        "close_at_touch": st.sampled_from([0, 1]),
        "max_drawdown": st.sampled_from([0, 50_000, 5_000_000]),
    }
)


def decisions(ev, seed, every=3):
    rng = np.random.default_rng(seed)
    n = len(ev["ts"])
    idx = np.sort(rng.choice(n, max(1, n // every), replace=False)).astype(np.int64)
    # Quarter ticks: ties between candidate positions are reached, and all sums are exact.
    mu = rng.integers(-24, 25, len(idx)) / 4.0
    return idx, mu, rng.integers(1, 5, len(idx)) / 2.0, rng.integers(0, 5, len(idx)) / 4.0


@settings(max_examples=250, deadline=None)
@given(st.integers(0, 2**31), configs)
def test_native_equals_reference_on_arbitrary_books(seed, cfg):
    ev = random_events(seed, 150)
    r = compare(ev, *decisions(ev, seed), cfg)
    check_accounting(r)


@pytest.mark.parametrize("policy", [0, 1])
@pytest.mark.parametrize("queue", [0, 1, 2])
def test_native_equals_reference_on_realistic_flow(events, policy, queue):
    idx = sampling.sample_rows(events, 100_000_000, start_ns=schema.OPEN_NS)
    rng = np.random.default_rng(queue)
    mu = rng.normal(0, 2, len(idx))
    ones = np.ones(len(idx))
    cfg = {
        "policy": policy, "queue": queue, "latency_ns": 2_000_000, "fee_take": 30, "fee_make": -20,
        "max_lots": 3, "cost_mult": 0.1, "skew": 0.2, "alpha_weight": 0.3,
    }  # fmt: skip
    r = compare(events, idx, mu, ones, ones, cfg)
    assert r["filled"] > 0
    check_accounting(r)


def check_accounting(r):
    f = r["fills"]
    cash = -(f["qty"] * f["price"]).sum() - f["fee"].sum()
    assert cash == r["cash"] and f["fee"].sum() == r["fees"]
    assert f["qty"].sum() == r["unliquidated"]
    assert np.abs(f["qty"]).sum() == r["filled"]
    if r["unliquidated"] == 0:
        assert r["final_equity"] == cash


def flat_book(n, bid=1_000_000, ask=1_000_200, size=1000, step=1_000_000):
    ev = schema.empty(n)
    ev["ts"][:] = schema.OPEN_NS + np.arange(n) * step
    ev["seq"][:] = np.arange(1, n + 1)
    ev["type"][:] = ord("X")
    ev["side"][:] = 1
    ev["price"][:] = 1  # an event far from anything we do
    ev["flags"][:] = 1
    ev["bid_px"][:, 0], ev["bid_sz"][:, 0] = bid, size
    ev["ask_px"][:, 0], ev["ask_sz"][:, 0] = ask, size
    return ev


def run(ev, idx, mu, **cfg):
    n = len(idx)
    mu = np.asarray(mu, float)
    return compare(ev, np.asarray(idx, np.int64), mu, np.ones(n), np.zeros(n), cfg)


def test_round_trip_costs_spread_and_fees():
    r = run(flat_book(10), [2, 5, 8], [1.0, -1.0, 0.0], fee_take=30, max_lots=1)
    # Buy 100 at the ask, flip to short 100 (sell 200 at the bid), buy back at the ask.
    assert r["fills"]["qty"].tolist() == [100, -200, 100]
    assert r["cash"] == -100 * 200 - 100 * 200 - 400 * 30


def test_order_arrives_after_latency():
    ev = flat_book(10)
    ev["ask_px"][5:, 0] = 1_000_500  # ask moves at 5 ms
    for lat, price in ((2_500_000, 1_000_200), (3_000_000, 1_000_500), (3_000_001, 1_000_500)):
        # Decision at 2 ms. Arrival exactly with an event acts after that event.
        r = run(ev, [2, 8], [1.0, 1.0], latency_ns=lat)
        assert r["fills"]["price"][0] == price
        s = analysis.summary(ev, r)
        assert s["fills"] == 2


def test_price_protection_prevents_the_fill():
    ev = flat_book(10)
    ev["ask_px"][5:, 0] = 1_000_500
    r = run(ev, [2, 8], [1.0, 0.0], latency_ns=4_000_000, slip_ticks=0)
    assert r["filled"] == 0 and r["requested"] == 100


def test_no_second_helping_of_the_same_liquidity():
    ev = flat_book(12, size=100)
    r = run(ev, [1, 3, 5, 8], [1.0, 1.0, 1.0, 0.0], max_lots=3)
    assert r["fills"]["qty"][0] == 100 and r["filled"] == 200  # one buy, one liquidation
    ev["type"][4], ev["side"][4], ev["price"][4], ev["size"][4] = ord("A"), -1, 1_000_200, 100
    assert run(ev, [1, 3, 5, 8], [1.0, 1.0, 1.0, 0.0], max_lots=3)["filled"] > 200  # refreshed


def test_utility_policies_order():
    ev = flat_book(6)  # spread 2 ticks: round trip 2 ticks plus fees
    for cost_mult, mu, traded in (
        (0.0, 0.5, True),
        (1.0, 0.5, False),
        (1.0, 1.9, False),
        (1.0, 2.1, True),
    ):
        r = run(ev, [1, 4], [mu, mu], cost_mult=cost_mult)
        assert (r["filled"] > 0) == traded
    # With risk aversion the position is the interior optimum mu / (2 gamma sigma^2).
    r = run(ev, [1, 4], [3.0, 3.0], risk_aversion=0.5, max_lots=10)
    assert r["position"].tolist()[-1] == 300
    # Uncertainty shrinks the forecast past zero.
    n = compare(
        ev, np.array([1, 4]), np.array([1.0, 1.0]), np.ones(2), np.full(2, 2.0), {"unc_mult": 1.0}
    )
    assert n["filled"] == 0


def queue_case(events_after, queue, lat=0):
    """Quote joins a 1000-share bid queue at event 1 (entry_seq <= 2 is ahead)."""
    ev = flat_book(12)
    for i, (kind, size, entry) in events_after.items():
        ev["type"][i], ev["side"][i], ev["price"][i] = ord(kind), 1, 1_000_000
        ev["size"][i], ev["entry_seq"][i] = size, entry
    return run(ev, [1, 11], [0.0, 0.0], policy=1, queue=queue, half_spread=1.0, latency_ns=lat)


def test_queue_models():
    # A cancel ahead of us then an execution of an order behind us.
    case = {4: ("D", 900, 1), 6: ("E", 100, 1), 7: ("E", 60, 5)}
    assert queue_case(case, reference.EXACT)["filled"] == 120  # 60 filled, 60 liquidated
    assert queue_case(case, reference.PESSIMISTIC)["filled"] == 0  # 900 cancels came from behind
    assert queue_case(case, reference.OPTIMISTIC)["filled"] == 200  # first trade fills 100
    # Executions of orders ahead of us never fill us under exact priority.
    ahead = {4: ("E", 100, 1), 6: ("E", 100, 2)}
    assert queue_case(ahead, reference.EXACT)["filled"] == 0


def test_optimistic_fills_at_least_as_much(events):
    idx = sampling.sample_rows(events, 100_000_000, start_ns=schema.OPEN_NS)
    z = np.zeros(len(idx))
    got = [
        _core.backtest(events, idx, z, z + 1, z, {"policy": 1, "queue": q, "max_lots": 1000})[
            "filled"
        ]
        for q in (0, 1, 2)
    ]
    assert got[0] <= got[1] <= got[2] and got[2] > 0


def test_drawdown_limit_flattens_and_stops():
    ev = flat_book(40)
    ev["bid_px"][10:, 0] -= 20_000
    ev["ask_px"][10:, 0] -= 20_000
    r = run(ev, list(range(1, 35)), [1.0] * 34, max_drawdown=100_000)
    assert r["killed"] == 1 and r["position"][-1] == 0
    assert (r["fills"]["qty"] == [100, -100]).all()


def test_position_limit_holds(events):
    idx = sampling.sample_rows(events, 100_000_000, start_ns=schema.OPEN_NS)
    rng = np.random.default_rng(0)
    for policy in (0, 1):
        r = _core.backtest(
            events, idx, rng.normal(0, 3, len(idx)), np.ones(len(idx)), np.zeros(len(idx)),
            {"policy": policy, "max_lots": 2, "queue": 2},
        )  # fmt: skip
        assert np.abs(r["position"]).max() <= (200 if policy == 0 else 300)


def test_block_pnl_adds_up(events):
    idx = sampling.sample_rows(events, 100_000_000, start_ns=schema.OPEN_NS)
    mu = np.random.default_rng(1).normal(0, 2, len(idx))
    r = _core.backtest(events, idx, mu, np.ones(len(idx)), np.zeros(len(idx)), {"fee_take": 30})
    ts = events["ts"][idx]
    b = analysis.pnl_by_block(r, ts, int(ts[0]), int(ts[-1]), 10_000_000_000)
    assert abs(b.sum() - r["final_equity"] / 1e4) < 1e-9
    s = analysis.summary(events, r)
    assert s["net_pnl"] < 0  # random signals pay the spread
    # Shortfall decomposes into delay and spread, and with zero latency there is no delay.
    assert abs(s["delay_ticks"]) < 1e-12 and s["spread_paid_ticks"] > 0


def test_rejects_bad_input(events):
    z = np.zeros(1)
    with pytest.raises(KeyError):
        _core.backtest(events, np.array([1]), z, z, z, {"typo": 1})
    with pytest.raises(ValueError):
        _core.backtest(events, np.array([10**9]), z, z, z, {})
    with pytest.raises(ValueError):
        _core.backtest(events, np.array([1]), z, z, z, {"lot": 0})
