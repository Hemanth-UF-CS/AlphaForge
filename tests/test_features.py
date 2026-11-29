import numpy as np
import pytest
from conftest import random_events
from hypothesis import given, settings
from hypothesis import strategies as st

from alphaforge import _core
from alphaforge.data.schema import OPEN_NS
from alphaforge.features import reference, sampling, vectorized


@pytest.mark.parametrize("seed", range(4))
def test_window_sums_agree_everywhere(seed):
    ev = random_events(seed, 300)
    want = reference.window_sums(ev)
    assert np.array_equal(vectorized.window_sums(ev), want)
    assert np.array_equal(_core.window_sums(ev), want)
    assert np.array_equal(_core.window_sums_eager(ev), want)


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**31), st.integers(1, 900))
def test_native_strategies_match_numpy(seed, n):
    ev = random_events(seed, n)
    want = vectorized.window_sums(ev)
    assert np.array_equal(_core.window_sums(ev), want)
    assert np.array_equal(_core.window_sums_eager(ev), want)


def test_ring_growth_is_exercised():
    # More than 4096 events inside every clock window forces both rings to grow mid-stream.
    ev = random_events(3, 200)
    big = {k: np.ascontiguousarray(np.concatenate([v] * 70)) for k, v in ev.items()}
    big["ts"] = OPEN_NS + np.arange(len(big["ts"]), dtype=np.int64) * 5_000
    big["seq"] = np.arange(1, len(big["ts"]) + 1, dtype=np.int64)
    want = vectorized.window_sums(big)
    assert np.array_equal(_core.window_sums(big), want)
    assert np.array_equal(_core.window_sums_eager(big), want)


def test_feature_matrix_matches_numpy(events):
    rows = sampling.sample_rows(events, 10_000_000, start_ns=OPEN_NS)
    a = _core.features(events, rows, OPEN_NS)
    b = vectorized.features(events, rows)
    assert a.shape == (len(rows), len(_core.feature_names()))
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
    assert np.array_equal(a, _core.features_eager(events, rows, OPEN_NS))


def test_sparse_sampling_equals_dense(events):
    # Windows are evaluated lazily, so skipping rows must not change the rows that remain.
    n = len(events["ts"])
    dense = _core.features(events, np.arange(n), OPEN_NS)
    rows = np.sort(np.random.default_rng(0).choice(n, 150, replace=False))
    assert np.array_equal(_core.features(events, rows, OPEN_NS), dense[rows])


def test_polars_matches_on_unique_timestamps():
    ev = random_events(11, 500, ties=False)
    got = vectorized.polars_window_sums(ev)
    assert np.array_equal(got, vectorized.window_sums(ev)[:, :4])


def test_ofi_hand_examples():
    f = reference.level_ofi
    assert f((100, 5, 101, 7), (100, 9, 101, 7)) == 4  # bid grew
    assert f((100, 5, 101, 7), (99, 3, 101, 7)) == -5  # bid queue gone
    assert f((100, 5, 101, 7), (100, 5, 101, 2)) == 5  # ask depleted
    assert f((100, 5, 101, 7), (101, 2, 102, 4)) == 2 + 7  # both moved up
    assert f((100, 5, 0, 0), (100, 5, 101, 8)) == -8  # ask appeared


def test_rejects_wrong_dtype(events):
    bad = dict(events, price=events["price"].astype(np.int64))
    with pytest.raises(TypeError):
        _core.features(bad, np.array([0]), OPEN_NS)
    with pytest.raises(ValueError):
        _core.features(events, np.array([5, 5]), OPEN_NS)


def test_forward_returns_by_scan(events):
    rows = sampling.sample_rows(events, 50_000_000, start_ns=OPEN_NS)[:60]
    hs = (100_000_000, 1_000_000_000)
    y = sampling.forward_returns(events, rows, hs, latency_ns=1_000_000)
    ts, b, a = events["ts"], events["bid_px"][:, 0], events["ask_px"][:, 0]

    def mid(t):
        best = np.nan
        for i in range(len(ts)):
            if ts[i] > t:
                break
            if b[i] > 0 and a[i] > 0 and a[i] - b[i] <= sampling.MAX_SPREAD:
                best = (int(b[i]) + int(a[i])) / 2
        return best

    for k, r in enumerate(rows[:15]):
        for j, h in enumerate(hs):
            t = ts[r] + 1_000_000
            assert y[k, j] == (mid(t + h) - mid(t)) / 100


def test_labels_unknown_past_the_end(events):
    rows = np.array([len(events["ts"]) - 1])
    assert np.isnan(sampling.forward_returns(events, rows, (1,))).all()


def test_sample_rows_respects_gap_and_state(events):
    rows = sampling.sample_rows(events, 20_000_000, start_ns=OPEN_NS)
    assert (np.diff(events["ts"][rows]) >= 20_000_000).all()
    assert (events["ask_px"][rows, 0] > events["bid_px"][rows, 0]).all()


def test_stub_quotes_are_not_a_reference_price(events):
    ev = {k: v.copy() for k, v in events.items()}
    i = len(ev["ts"]) // 2
    ev["ask_px"][i:, :] = np.where(ev["ask_px"][i:, :] > 0, ev["ask_px"][i:, :] + 1_000_000, 0)
    assert (sampling.sample_rows(ev, 1, start_ns=OPEN_NS) < i).all()
    before, after = sampling.mid_at(ev, ev["ts"][[i - 1, -1]])
    assert before == after
