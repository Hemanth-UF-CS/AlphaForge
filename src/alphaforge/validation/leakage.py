"""Executable statements of "no look-ahead". Each raises on a violation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from alphaforge.data.schema import Events, take

FeatureFn = Callable[[Events, np.ndarray], np.ndarray]


def check_truncation(fn: FeatureFn, ev: Events, rows: np.ndarray, probes: int = 25, seed=0) -> None:
    """Features at a row must not change when everything after it is deleted."""
    full = fn(ev, rows)
    pick = np.random.default_rng(seed).choice(len(rows), min(probes, len(rows)), replace=False)
    for k in pick:
        cut = take(ev, slice(0, rows[k] + 1))
        if not np.array_equal(fn(cut, rows[k : k + 1])[0], full[k], equal_nan=True):
            raise AssertionError(f"features at row {rows[k]} depend on later events")


def check_future_noise(fn: FeatureFn, ev: Events, rows: np.ndarray, cut: int, seed=0) -> None:
    """Scrambling the future must leave every feature up to `cut` untouched. Catches leaks that only
    show with the full-length arrays in place, such as global normalisation."""
    rng = np.random.default_rng(seed)
    noisy = {k: v.copy() for k, v in ev.items()}
    perm = cut + 1 + rng.permutation(len(ev["ts"]) - cut - 1)
    for k in noisy:
        if k not in ("ts", "seq"):
            noisy[k][cut + 1 :] = ev[k][perm]
    past = rows[rows <= cut]
    a, b = fn(ev, rows)[: len(past)], fn(noisy, rows)[: len(past)]
    if not np.array_equal(a, b, equal_nan=True):
        raise AssertionError("features before the cut changed with the future")


def check_labels_are_future(ts: np.ndarray, first: np.ndarray, end: np.ndarray) -> None:
    """Labels start no earlier than the decision and resolve strictly later."""
    if (first < ts).any() or (end <= first).any():
        raise AssertionError("a label starts before its decision or does not extend past it")


def check_train_only(fit: Callable[[np.ndarray], object], x: np.ndarray, train: np.ndarray) -> None:
    """A fitted transform must ignore rows outside the training set."""
    other = x.copy()
    mask = np.ones(len(x), bool)
    mask[train] = False
    other[mask] = 1e6
    a, b = fit(x[train]), fit(other[train])
    for u, v in zip(np.atleast_1d(a), np.atleast_1d(b)):
        if not np.array_equal(u, v):
            raise AssertionError("transform uses rows outside the training set")


def suspicious(x: np.ndarray, y: np.ndarray, names: list[str], limit: float = 0.5) -> list[str]:
    """Features whose correlation with a future return is too good to be true."""
    xc = x - x.mean(axis=0)
    yc = y - y.mean()
    den = np.sqrt((xc**2).sum(axis=0) * (yc**2).sum())
    c = np.divide(xc.T @ yc, den, out=np.zeros(len(names)), where=den > 0)
    return [n for n, v in zip(names, c) if abs(v) > limit]
