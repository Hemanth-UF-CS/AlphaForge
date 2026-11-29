from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from alphaforge.stats import linear


class Platt:
    def fit(self, score, y):
        b = linear.logistic(np.asarray(score)[:, None], np.asarray(y, float))
        self.a, self.b = b
        return self

    def predict(self, score):
        return 1 / (1 + np.exp(-(self.a + self.b * np.asarray(score))))


class Isotonic:
    def fit(self, score, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(score, y)
        return self

    def predict(self, score):
        return self.m.predict(score)


def variance_scale(y, mu, var, axis=0) -> np.ndarray:
    """Factor that gives standardised residuals unit variance, fit on a validation block."""
    return np.mean((y - mu) ** 2 / var, axis=axis)


def conformal_radius(resid_over_sd: np.ndarray, level: float) -> float:
    """Split-conformal multiplier with the finite-sample correction. Its coverage guarantee needs
    exchangeability, which time series do not have; here it is a calibration heuristic."""
    n = len(resid_over_sd)
    q = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(np.abs(resid_over_sd), q, method="higher"))
