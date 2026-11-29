"""Multi-output models on standardised rows. All share fit(x, y, xv, yv) and predict(x) -> [n, H];
the validation block picks regularisation, never the test block."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from alphaforge.stats import linear


def _mse(y, p):
    return ((y - p) ** 2).mean(axis=0)


class Zero:
    def fit(self, x, y, xv, yv):
        self.h = y.shape[1]
        return self

    def predict(self, x):
        return np.zeros((len(x), self.h))


@dataclass
class Ridge:
    lambdas: tuple[float, ...] = (1e1, 1e2, 1e3, 1e4, 1e5)
    columns: list[int] | None = None
    lam: np.ndarray = field(default=None, repr=False)

    def _x(self, x):
        return np.asarray(x if self.columns is None else x[:, self.columns], np.float64)

    def fit(self, x, y, xv, yv):
        x, xv = self._x(x), self._x(xv)
        self.mx, self.my = x.mean(0), y.mean(0)
        xc, yc = x - self.mx, y - self.my
        w, q = np.linalg.eigh(xc.T @ xc)
        proj = q.T @ (xc.T @ yc)
        fits = [q @ (proj / (np.maximum(w, 0) + lam)[:, None]) for lam in self.lambdas]
        err = np.stack([_mse(yv, (xv - self.mx) @ b + self.my) for b in fits])
        pick = err.argmin(axis=0)
        self.lam = np.array(self.lambdas)[pick]
        self.b = np.column_stack([fits[k][:, j] for j, k in enumerate(pick)])
        return self

    def predict(self, x):
        return (self._x(x) - self.mx) @ self.b + self.my


@dataclass
class Lasso:
    n_lambda: int = 12
    nonzero: list[int] = field(default_factory=list)

    def fit(self, x, y, xv, yv):
        x, xv = np.asarray(x, np.float64), np.asarray(xv, np.float64)
        self.mx, self.my = x.mean(0), y.mean(0)
        xc = x - self.mx
        out = []
        self.nonzero = []
        for j in range(y.shape[1]):
            yc = y[:, j] - self.my[j]
            top = np.abs(xc.T @ yc).max() / len(yc)
            b, best = np.zeros(x.shape[1]), (np.inf, None)
            for lam in top * np.logspace(0, -2.5, self.n_lambda):
                b = linear.lasso(xc, yc, lam, b, tol=1e-5, iters=300)
                e = ((yv[:, j] - self.my[j] - (xv - self.mx) @ b) ** 2).mean()
                if e < best[0]:
                    best = (e, b.copy())
            out.append(best[1])
            self.nonzero.append(int((best[1] != 0).sum()))
        self.b = np.column_stack(out)
        return self

    def predict(self, x):
        return (np.asarray(x, np.float64) - self.mx) @ self.b + self.my


@dataclass
class PCARidge:
    k: int = 10

    def fit(self, x, y, xv, yv):
        self.mean, self.v, self.ratio = linear.pca(np.asarray(x, np.float64), self.k)
        self.inner = Ridge().fit(self._z(x), y, self._z(xv), yv)
        return self

    def _z(self, x):
        return (np.asarray(x, np.float64) - self.mean) @ self.v.T

    def predict(self, x):
        return self.inner.predict(self._z(x))


@dataclass
class Boosted:
    """Histogram gradient boosting, one ensemble per horizon. Rounds are chosen on the validation
    block: scikit-learn's own early stopping would hold out random rows, whose labels overlap the
    training rows'."""

    rounds: int = 200
    leaves: int = 15
    rate: float = 0.05
    min_leaf: int = 500
    l2: float = 10.0
    seed: int = 0

    def fit(self, x, y, xv, yv):
        self.models, self.best = [], []
        for j in range(y.shape[1]):
            m = HistGradientBoostingRegressor(
                max_iter=self.rounds,
                max_leaf_nodes=self.leaves,
                learning_rate=self.rate,
                min_samples_leaf=self.min_leaf,
                l2_regularization=self.l2,
                early_stopping=False,
                random_state=self.seed,
            ).fit(x, y[:, j])
            err = [((yv[:, j] - p) ** 2).mean() for p in m.staged_predict(xv)]
            base = ((yv[:, j] - y[:, j].mean()) ** 2).mean()
            k = int(np.argmin(err)) + 1 if min(err) < base else 0
            self.models.append((m, y[:, j].mean()))
            self.best.append(k)
        return self

    def predict(self, x):
        out = np.empty((len(x), len(self.models)))
        for j, ((m, mean), k) in enumerate(zip(self.models, self.best)):
            out[:, j] = mean
            if k:
                for r, p in enumerate(m.staged_predict(x), 1):
                    if r == k:
                        out[:, j] = p
                        break
        return out
