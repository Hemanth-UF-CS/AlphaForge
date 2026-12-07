import numpy as np
import pytest

from alphaforge import _core
from alphaforge.data.schema import OPEN_NS
from alphaforge.features import sampling, vectorized
from alphaforge.validation import leakage, splits


def native(ev, rows):
    return _core.features(ev, rows, OPEN_NS)


@pytest.fixture(scope="module")
def rows(events):
    return sampling.sample_rows(events, 20_000_000, start_ns=OPEN_NS)


@pytest.mark.parametrize("fn", [native, vectorized.features])
def test_features_are_causal(fn, events, rows):
    leakage.check_truncation(fn, events, rows)
    leakage.check_future_noise(fn, events, rows, int(rows[len(rows) // 2]))


def test_checks_catch_a_centred_window(events, rows):
    def peeking(ev, r):
        m = (ev["bid_px"][:, 0] + ev["ask_px"][:, 0]).astype(float)
        return np.convolve(m, np.ones(5) / 5, "same")[r, None]

    with pytest.raises(AssertionError):
        leakage.check_truncation(peeking, events, rows)
    with pytest.raises(AssertionError):
        leakage.check_future_noise(peeking, events, rows, int(rows[len(rows) // 2]))


def test_checks_catch_global_scaling(events, rows):
    def scaled(ev, r):
        x = native(ev, r)
        return (x - x.mean(0)) / (x.std(0) + 1e-9)

    with pytest.raises(AssertionError):
        leakage.check_future_noise(scaled, events, rows, int(rows[len(rows) // 2]))


def test_sampling_rule_is_causal_up_to_the_burst(events, rows):
    """Dropping the future can only change whether the final row counts as a burst's last."""
    cut = int(rows[200]) + 1
    short = {k: np.ascontiguousarray(v[:cut]) for k, v in events.items()}
    got = sampling.sample_rows(short, 20_000_000, start_ns=OPEN_NS)
    assert np.array_equal(got, rows[rows < cut])


def test_labels_do_not_see_the_past(events, rows):
    """Changing every book before t + L leaves the label's end point alone, and changing anything
    after t + L + h changes nothing at all."""
    k, lat, h = 50, 1_000_000, 500_000_000
    r = rows[k : k + 1]
    t1 = int(events["ts"][r[0]]) + lat + h
    cut = int(np.searchsorted(events["ts"], t1, side="right"))
    ev = {n: v.copy() for n, v in events.items()}
    ev["bid_px"][cut:] = 1
    ev["ask_px"][cut:] = 3
    a = sampling.forward_returns(events, r, (h,), lat)
    assert np.array_equal(a, sampling.forward_returns(ev, r, (h,), lat))


def make_panel(n=4000, span=60, seed=0):
    rng = np.random.default_rng(seed)
    start = np.sort(rng.integers(0, 3600, n)).astype(np.int64) * 10**9
    return start, start + span * 10**9


def test_walk_forward_folds_hold_their_promises():
    start, end = make_panel()
    wf = splits.PurgedWalkForward(n_folds=4)
    folds = list(wf.split(start, end))
    assert len(folds) == 4
    for f in folds:
        splits.check_fold(start, end, f, wf.embargo_ns)
        assert len(f.train) and len(f.valid) and len(f.test)
        # Brute force: no training label interval touches any test or validation start.
        lo = start[f.valid].min()
        assert not ((start[f.train] >= lo) | (end[f.train] >= lo)).any()
    tests = np.concatenate([f.test for f in folds])
    assert len(np.unique(tests)) == len(tests)


def test_check_fold_rejects_unpurged_split():
    start, end = make_panel()
    n = len(start)
    naive = splits.Fold(np.arange(n // 2), np.arange(0), np.arange(n // 2, n), (0, 0))
    with pytest.raises(AssertionError, match="resolves"):
        splits.check_fold(start, end, naive, 0)
    overlap = splits.Fold(np.arange(10), np.arange(5, 8), np.arange(n - 5, n), (0, 0))
    with pytest.raises(AssertionError, match="share"):
        splits.check_fold(start, end, overlap, 0)


def test_unpurged_random_split_manufactures_skill():
    """Why the splits look like this: on pure noise, a nearest neighbour model 'predicts' when train
    and test rows share label windows, and stops doing so once they are purged."""
    from sklearn.neighbors import KNeighborsRegressor

    rng = np.random.default_rng(1)
    n, h = 3000, 60
    r = rng.standard_normal(n + h)
    y = np.convolve(r, np.ones(h), "valid")[:n]
    x = np.column_stack([np.cumsum(rng.standard_normal(n)) for _ in range(3)])  # unrelated to r
    perm = rng.permutation(n)
    a, b = perm[: n // 2], perm[n // 2 :]
    leaky = KNeighborsRegressor(5).fit(x[a], y[a]).predict(x[b])
    start = np.arange(n, dtype=np.int64) * 10**9
    f = next(
        splits.PurgedWalkForward(1, first_test=0.5, embargo_ns=0).split(start, start + h * 10**9)
    )
    tr = np.concatenate([f.train, f.valid])
    clean = KNeighborsRegressor(5).fit(x[tr], y[tr]).predict(x[f.test])
    r2 = lambda t, p: 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()  # noqa: E731
    assert r2(y[b], leaky) > 0.5
    assert r2(y[f.test], clean) < 0.05


def test_train_only_check():
    x = np.random.default_rng(0).standard_normal((100, 3))
    leakage.check_train_only(lambda a: a.mean(0), x, np.arange(50))


def test_suspicious_flags_a_leaked_label():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(500)
    x = np.column_stack([rng.standard_normal(500), y + 0.5 * rng.standard_normal(500)])
    assert leakage.suspicious(x, y, ["ok", "leak"]) == ["leak"]


def test_split_bounds_keep_epoch_nanoseconds():
    start = np.arange(101, dtype=np.int64)
    end = start + 2
    epoch = 1_750_000_000_000_000_000
    wf = splits.PurgedWalkForward(n_folds=3, first_test=0.42, valid_frac=0.15, embargo_ns=3)
    relative = list(wf.split(start, end))
    absolute = list(wf.split(start + epoch, end + epoch))

    assert absolute[-1].bounds[1] == epoch + 101
    assert absolute[-1].test[-1] == 100
    for expected, actual in zip(relative, absolute, strict=True):
        assert actual.bounds == tuple(epoch + bound for bound in expected.bounds)
        np.testing.assert_array_equal(actual.train, expected.train)
        np.testing.assert_array_equal(actual.valid, expected.valid)
        np.testing.assert_array_equal(actual.test, expected.test)
        splits.check_fold(start + epoch, end + epoch, actual, wf.embargo_ns)

    expected_holdout = splits.holdout(start, end, 0.15, 3)
    actual_holdout = splits.holdout(start + epoch, end + epoch, 0.15, 3)
    for actual, expected in zip(actual_holdout, expected_holdout, strict=True):
        np.testing.assert_array_equal(actual, expected)
