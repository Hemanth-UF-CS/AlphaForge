"""Covariance estimation, cost-aware optimisation and tail risk: a synthetic factor model where the
truth is known, then the twelve symbols' ten-second returns where it is not."""

from __future__ import annotations

import numpy as np

from alphaforge.data.schema import OPEN_NS
from alphaforge.experiments import panel
from alphaforge.experiments.tracker import Run
from alphaforge.features import sampling
from alphaforge.finance import covariance, portfolio, risk
from alphaforge.validation import bootstrap as bs


def factor_cov(n: int, k: int, rng) -> np.ndarray:
    b = np.column_stack([rng.normal(1, 0.3, n), rng.normal(0, 0.4, (n, k - 1))])
    return (
        b @ np.diag([1.0] + [0.35] * (k - 1)) ** 2 @ b.T + np.diag(rng.uniform(0.5, 1.5, n) ** 2)
    ) * 1e-4


def synthetic(c: dict) -> dict:
    rng = np.random.default_rng(c["seed"])
    n = c["assets"]
    rows = []
    for t in c["lengths"]:
        acc = {k: [] for k in covariance.ESTIMATORS}
        for _ in range(c["repeats"]):
            cov = factor_cov(n, 4, rng)
            x = rng.multivariate_normal(np.zeros(n), cov, t)
            opt = portfolio.min_variance(cov)
            best = opt @ cov @ opt
            for k, f in covariance.ESTIMATORS.items():
                s = f(x)
                w = portfolio.min_variance(s + 1e-12 * np.eye(n))
                acc[k].append(
                    [np.sqrt(w @ cov @ w / best), np.sqrt(w @ s @ w / (w @ cov @ w)),
                     np.linalg.norm(s - cov) / np.linalg.norm(cov), np.abs(w).sum()]
                )  # fmt: skip
        for k, v in acc.items():
            m = np.mean(v, axis=0)
            rows.append(
                {"t": t, "estimator": k, "risk_vs_optimal": m[0], "predicted_over_realised": m[1],
                 "frobenius_error": m[2], "gross": m[3]}
            )  # fmt: skip
    return {"assets": n, "repeats": c["repeats"], "rows": rows}


def cost_aware(c: dict) -> dict:
    """Multi-period trading on a decaying synthetic forecast: re-optimise every period with three
    ideas of what trading costs, and pay the true cost."""
    rng = np.random.default_rng(c["seed"] + 1)
    n, t = c["assets"], c["periods"]
    cov = factor_cov(n, 4, rng)
    chol = np.linalg.cholesky(cov)
    rho, strength = 0.9, 0.15 * np.sqrt(np.diag(cov))
    lin = np.full(n, 5e-4)
    sig = np.zeros(n)
    hold = {k: np.zeros(n) for k in ("ignores cost", "knows cost", "doubles cost")}
    charge = {"ignores cost": 0.0, "knows cost": 1.0, "doubles cost": 2.0}
    net = {k: [] for k in hold}
    gross = {k: [] for k in hold}
    turn = {k: 0.0 for k in hold}
    for _ in range(t):
        sig = rho * sig + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        mu = strength * sig
        r = mu + chol @ rng.standard_normal(n)
        for k, w0 in hold.items():
            w = portfolio.admm_l1(mu, cov, c["gamma"], w0, charge[k] * lin, tol=1e-9)
            cost = lin @ np.abs(w - w0)
            turn[k] += np.abs(w - w0).sum()
            gross[k].append(w @ r)
            net[k].append(w @ r - cost)
            hold[k] = w
    return {
        "periods": t,
        "rows": [
            {"policy": k, "gross_mean": np.mean(gross[k]), "net_mean": np.mean(net[k]),
             "net_sd": np.std(net[k]), "turnover_per_period": turn[k] / t,
             "net_per_unit_risk": np.mean(net[k]) / np.std(net[k]), "net_utility": np.mean(net[k]) - 0.5 * c["gamma"] * np.var(net[k])}
            for k in hold
        ],
    }  # fmt: skip


def bars(events, width_ns: int) -> tuple[np.ndarray, list[str]]:
    end = min(int(ev["ts"][-1]) for ev in events.values())
    grid = np.arange(OPEN_NS + 120 * 10**9, end, width_ns)
    m = np.column_stack([sampling.mid_at(ev, grid) for ev in events.values()])
    return np.diff(np.log(m), axis=0) * 1e4, list(events)  # basis points


def portfolio_experiment(run: Run) -> None:
    c = run.config
    run.log(synthetic=synthetic(c), cost_aware=cost_aware(c))
    run.use_day("dev")
    x, names = bars(panel.load_events("dev"), int(c["bar_seconds"] * 1e9))
    half = len(x) // 2
    lo, hi = np.quantile(x[:half], [0.002, 0.998], axis=0)
    clipped = int(((x < lo) | (x > hi)).sum())
    x = np.clip(x, lo, hi)
    train, test = x[:half], x[half:]
    w_eq = np.full(len(names), 1 / len(names))
    rows = []
    for look in c["lookbacks"]:
        est = {k: f(train[-look:]) for k, f in covariance.ESTIMATORS.items()}
        est["ewma"] = covariance.ewma(train[-look:], look / 4)
        for k, s in est.items():
            w = portfolio.min_variance(s)
            rows.append(
                {"lookback": look, "estimator": k, "realised_vol_bp": float(np.std(test @ w)),
                 "predicted_vol_bp": float(np.sqrt(w @ s @ w)), "gross": float(np.abs(w).sum())}
            )  # fmt: skip
    rows.append(
        {"lookback": 0, "estimator": "equal weight", "realised_vol_bp": float(np.std(test @ w_eq))}
    )
    run.log(
        real_min_variance=rows,
        bars=len(x),
        clipped_returns=clipped,
        eigen_share=np.linalg.eigvalsh(np.corrcoef(train.T))[::-1] / len(names),
    )

    # Rolling one-bar VaR of the equal-weight book.
    pnl = x @ w_eq
    win = c["var_window"]
    out = []
    for a in (0.95, 0.99):
        for name, fn in {
            "historical": lambda v, a=a: risk.historical_var(v, a),
            "gaussian": lambda v, a=a: risk.gaussian_var(v.mean(), v.std(), a),
            "cornish-fisher": lambda v, a=a: risk.cornish_fisher_var(v, a),
            "ewma gaussian": lambda v, a=a: risk.gaussian_var(
                0.0, np.sqrt(covariance.ewma(v[:, None], 30)[0, 0]), a
            ),
        }.items():
            br = np.array([-pnl[t] > fn(pnl[t - win : t]) for t in range(win, len(pnl))])
            out.append(
                {"alpha": a, "method": name, "breach_rate": float(br.mean()), "n": len(br),
                 "kupiec_p": risk.kupiec(br, a), "independence_p": risk.christoffersen(br)}
            )  # fmt: skip
    run.log(var_backtest=out)

    cov = covariance.ledoit_wolf(train)[0]
    ix = {n: i for i, n in enumerate(names)}
    sd = np.sqrt(np.diag(cov))
    books = {
        "equal weight": w_eq,
        "min variance": portfolio.min_variance(cov),
        "min CVaR (long only)": portfolio.min_cvar(train, 0.95)[0],
    }
    scen = {
        "SPY -5 sd": {ix["SPY"]: -5 * sd[ix["SPY"]]},
        "UVXY and TVIX +5 sd": {ix["UVXY"]: 5 * sd[ix["UVXY"]], ix["TVIX"]: 5 * sd[ix["TVIX"]]},
        "QQQ -5 sd, SPY flat": {ix["QQQ"]: -5 * sd[ix["QQQ"]], ix["SPY"]: 0.0},
    }
    run.log(
        books=[
            {"book": k, "oos_cvar95_bp": risk.historical_cvar(test @ w, 0.95),
             "oos_vol_bp": float(np.std(test @ w)),
             "oos_vol_ci": bs.bootstrap(
                 bs.block_sums(np.arange(len(test)) // 30,
                               np.column_stack([np.ones(len(test)), test @ w, (test @ w) ** 2])),
                 lambda s: np.sqrt(np.maximum(s[..., 2] / s[..., 0] - (s[..., 1] / s[..., 0]) ** 2, 0)),
             ).row(),
             "stress_bp": {s: v["pnl"] for s, v in risk.stress(w, cov, scen).items()}}
            for k, w in books.items()
        ]
    )  # fmt: skip
