from __future__ import annotations

import numpy as np


def sample(x: np.ndarray) -> np.ndarray:
    z = x - x.mean(axis=0)
    return z.T @ z / len(x)


def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit and Wolf (2004): shrink to mean-variance times identity with the intensity that
    minimises expected Frobenius loss, b^2 / d^2, both estimated from the data."""
    n, p = x.shape
    z = x - x.mean(axis=0)
    s = z.T @ z / n
    mu = np.trace(s) / p
    d2 = ((s - mu * np.eye(p)) ** 2).sum() / p
    # E||z z' - S||^2 / n^2 summed over observations, via the fourth moments.
    b2 = (((z**2).T @ (z**2)).sum() / n - (s**2).sum()) / (n * p)
    b2 = min(max(b2, 0.0), d2)
    rho = b2 / d2 if d2 > 0 else 0.0
    return (1 - rho) * s + rho * mu * np.eye(p), float(rho)


def constant_correlation(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit and Wolf (2003), target with every correlation equal to the average."""
    t, n = x.shape
    z = x - x.mean(axis=0)
    s = z.T @ z / t
    sd = np.sqrt(np.diag(s))
    r = s / np.outer(sd, sd)
    rbar = (r.sum() - n) / (n * (n - 1))
    f = rbar * np.outer(sd, sd)
    np.fill_diagonal(f, sd**2)
    z2 = z**2
    pi_mat = z2.T @ z2 / t - s**2
    theta = (z**3).T @ z / t - (sd**2)[:, None] * s
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(pi_mat) + rbar * ((1 / sd)[:, None] * sd[None, :] * theta).sum()
    gamma = ((s - f) ** 2).sum()
    k = (pi_mat.sum() - rho) / gamma if gamma > 0 else 0.0
    d = float(np.clip(k / t, 0, 1))
    return d * f + (1 - d) * s, d


def ewma(x: np.ndarray, half_life: float) -> np.ndarray:
    w = 0.5 ** (np.arange(len(x))[::-1] / half_life)
    w /= w.sum()
    z = x - (w[:, None] * x).sum(axis=0)
    return (z * w[:, None]).T @ z


def clip_eigenvalues(x: np.ndarray) -> np.ndarray:
    """Replace correlation eigenvalues under the Marchenko-Pastur edge by their average."""
    n, p = x.shape
    s = sample(x)
    sd = np.sqrt(np.diag(s))
    w, v = np.linalg.eigh(s / np.outer(sd, sd))
    edge = (1 + np.sqrt(p / n)) ** 2
    noise = w < edge
    w2 = np.where(noise, w[noise].mean() if noise.any() else w, w)
    c = (v * w2) @ v.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d) * np.outer(sd, sd)


ESTIMATORS = {
    "sample": sample,
    "ledoit-wolf": lambda x: ledoit_wolf(x)[0],
    "constant correlation": lambda x: constant_correlation(x)[0],
    "eigenvalue clipping": clip_eigenvalues,
}
