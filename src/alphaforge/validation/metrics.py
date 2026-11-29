from __future__ import annotations

import numpy as np
from scipy import stats


def spearman(x, y) -> float:
    return float(stats.spearmanr(x, y).statistic)


def r2(y, pred) -> float:
    return float(1 - np.sum((y - pred) ** 2) / np.sum(y**2))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Multiclass: mean squared distance between the probability vector and the one-hot label."""
    return float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)))


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error over equal-mass bins."""
    order = np.argsort(conf)
    parts = np.array_split(order, bins)
    n = len(conf)
    return float(sum(len(b) / n * abs(conf[b].mean() - correct[b].mean()) for b in parts if len(b)))


def f1_macro(y: np.ndarray, pred: np.ndarray, k: int = 3) -> float:
    out = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c))
        den = np.sum(pred == c) + np.sum(y == c)
        out.append(2 * tp / den if den else 0.0)
    return float(np.mean(out))


def gaussian_nll(y, mu, sd) -> np.ndarray:
    return 0.5 * np.log(2 * np.pi * sd**2) + 0.5 * ((y - mu) / sd) ** 2


def gaussian_crps(y, mu, sd) -> np.ndarray:
    z = (y - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def coverage(y, mu, sd, levels=(0.5, 0.8, 0.9, 0.95)) -> dict[float, float]:
    """How often a central Gaussian interval holds the outcome."""
    return {q: float(np.mean(np.abs(y - mu) <= stats.norm.ppf(0.5 + q / 2) * sd)) for q in levels}
