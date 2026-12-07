"""Chronological splits that know how long labels last.

An observation made at time t with a label that resolves at `end` overlaps every test observation
made before `end`. Purging drops training rows whose label resolves after the test block begins
(less an embargo); the embargo also keeps training rows away from the other side of a test block,
which matters only for schemes that train on later data.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from math import ceil

import numpy as np


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    bounds: tuple[int, int]  # test block, ns


def purge(
    start: np.ndarray, end: np.ndarray, block: tuple[int, int], block_end: int, embargo: int
) -> np.ndarray:
    """Mask of rows that may be trained on when `block` is held out. `block_end` is when the last
    held-out label resolves."""
    before = end + embargo < block[0]
    after = start > block_end + embargo
    return before | after


@dataclass(frozen=True)
class PurgedWalkForward:
    """Expanding window. Each test block is preceded by its own validation block, also purged."""

    n_folds: int = 4
    first_test: float = 0.42  # fraction of the time span
    valid_frac: float = 0.15  # of the training span
    embargo_ns: int = 5_000_000_000

    def split(self, start: np.ndarray, end: np.ndarray) -> Iterator[Fold]:
        t0, t1 = int(start.min()), int(start.max()) + 1
        # Absolute Unix timestamps exceed float64's nanosecond precision. Compute
        # offsets before adding the integer timestamp, and keep the exclusive end exact.
        first = t0 + int(self.first_test * (t1 - t0))
        edges = (first + i * (t1 - first) // self.n_folds for i in range(self.n_folds + 1))
        for lo, hi in pairwise(edges):
            yield self._fold(start, end, t0, lo, hi)

    def _fold(self, start, end, t0, lo, hi) -> Fold:
        vlo = lo - ceil(self.valid_frac * (lo - t0))
        test = (start >= lo) & (start < hi)
        ahead = start < lo  # walk forward: never train on anything after the test block starts
        usable = ahead & purge(
            start, end, (lo, hi), int(end[test].max(initial=hi)), self.embargo_ns
        )
        valid = usable & (start >= vlo)
        train = usable & (start < vlo) & (end + self.embargo_ns < vlo)
        return Fold(*(np.flatnonzero(m) for m in (train, valid, test)), (lo, hi))


def holdout(start: np.ndarray, end: np.ndarray, valid_frac: float, embargo_ns: int):
    """Train and validation rows of a development period, for a model tested elsewhere."""
    t0, t1 = int(start.min()), int(start.max()) + 1
    vlo = t1 - ceil(valid_frac * (t1 - t0))
    return (
        np.flatnonzero((start < vlo) & (end + embargo_ns < vlo)),
        np.flatnonzero(start >= vlo),
    )


def check_fold(start: np.ndarray, end: np.ndarray, f: Fold, embargo_ns: int) -> None:
    """Asserts what the splits promise. Called on every fold of every experiment."""
    sets = [set(a.tolist()) for a in (f.train, f.valid, f.test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise AssertionError("folds share rows")
    for early, late in ((f.train, f.valid), (f.train, f.test), (f.valid, f.test)):
        if len(early) and len(late) and end[early].max() + embargo_ns >= start[late].min():
            raise AssertionError("a training label resolves inside a later block")
