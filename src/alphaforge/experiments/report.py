"""Figures (reports/figures) and Markdown tables (reports/tables.md), drawn only from results/*.json.

Nothing is typed in by hand: a number that is not in a result file cannot appear here.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from alphaforge.experiments import tracker

FIG = Path("reports/figures")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
)  # fmt: skip
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# A model keeps its colour in every figure.
COLOR = {
    "boosted trees": BLUE,
    "ridge": ORANGE,
    "latency-conditioned net": AQUA,
    "GRU on order flow": YELLOW,
    "CNN-LSTM on book": MAGENTA,
    "imbalance only": GREEN,
    "1 prediction": BLUE,
    "2 cost-adjusted": ORANGE,
    "3 full": AQUA,
}
LATS = ("0", "100 µs", "1 ms", "10 ms", "100 ms", "1 s")


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
            "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
            "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
            "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
            "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
            "axes.axisbelow": True, "lines.linewidth": 1.8, "lines.markersize": 5,
            "legend.frameon": False, "legend.fontsize": 8,
        }
    )  # fmt: skip


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def get(name: str) -> dict | None:
    try:
        return tracker.load(name)["metrics"]
    except FileNotFoundError:
        return None


def errbar(ax, x, rows, color, label, offset=0.0, marker="o"):
    e = np.array([r["estimate"] for r in rows])
    lo, hi = np.array([r["lo"] for r in rows]), np.array([r["hi"] for r in rows])
    ax.errorbar(
        np.asarray(x) + offset, e, yerr=[np.maximum(e - lo, 0), np.maximum(hi - e, 0)], color=color,
        marker=marker, capsize=0, elinewidth=1.2, label=label,
    )  # fmt: skip


def replication() -> None:
    a, b = get("01_cont_ofi"), get("02_queue_imbalance")
    if not a or not b:
        return
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    rows = sorted(a["symbols"], key=lambda r: r["r2_ofi"])
    y = np.arange(len(rows))
    ax[0].barh(y + 0.2, [r["r2_ofi"] for r in rows], 0.36, color=BLUE, label="order flow imbalance")
    ax[0].barh(y - 0.2, [r["r2_trades"] for r in rows], 0.36, color=ORANGE, label="trade imbalance")
    ax[0].set_yticks(y, [r["symbol"] for r in rows])
    ax[0].grid(axis="y", visible=False)
    ax[0].set(title="Same-interval R², 10 s bars", xlabel="R²")
    ax[0].legend(loc="lower right")
    d = np.array([r["depth_lots"] for r in rows])
    s = np.array([r["beta"] for r in rows])
    ax[1].scatter(d, s, color=BLUE, s=28)
    lam, se = a["depth_exponent"], a["depth_exponent_se"]
    g = np.geomspace(d.min(), d.max(), 20)
    ax[1].plot(g, np.exp(np.mean(np.log(s) + lam * np.log(d))) * g**-lam, color=MUTED, lw=1.2)
    for r in rows:
        ax[1].annotate(r["symbol"], (r["depth_lots"], r["beta"]), fontsize=6.5, color=MUTED,
                       xytext=(4, 2), textcoords="offset points")  # fmt: skip
    ax[1].set(xscale="log", yscale="log", xlabel="mean touch depth, round lots",
              ylabel="impact, ticks per lot", title=f"Impact ~ depth^-{lam:.2f} (se {se:.2f})")  # fmt: skip
    c = b["calibration"]
    ax[2].plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax[2].plot([q["p"] for q in c], [q["y"] for q in c], color=BLUE, marker="o")
    ax[2].set(xlabel="predicted P(next move up)", ylabel="observed share",
              title=f"Queue imbalance, held-out half\nmean AUC {b['mean_auc']:.2f}")  # fmt: skip
    fig.tight_layout()
    save(fig, "01_replication")


def significance() -> None:
    m = get("03_baselines")
    if not m:
        return
    rows = [r for r in m["univariate"] if r["horizon_s"] == 1.0]
    rows = sorted(rows, key=lambda r: -abs(r["ic"]))[:24][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for i, r in enumerate(rows):
        ok = r["q"] < 0.1
        ax.plot([0, r["ic"]], [i, i], color=BLUE if ok else GRID, lw=2)
        ax.plot(r["ic"], i, "o", color=BLUE if ok else "white", mec=BLUE if ok else MUTED)
    ax.plot([], [], "o", color=BLUE, label="q < 0.1")
    ax.plot([], [], "o", color="white", mec=MUTED, label="not significant")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)), [r["feature"] for r in rows])
    ax.grid(axis="y", visible=False)
    n, k = m["univariate_tests"], m["univariate_significant"]
    ax.set(xlabel="information coefficient, 1 s horizon",
           title=f"Strongest single features, first training fold\n{k} of {n} tests pass 10% FDR")  # fmt: skip
    ax.legend(loc="lower right")
    save(fig, "02_feature_significance")


def models() -> None:
    m, d = get("03_baselines"), get("05_deep")
    if not m:
        return
    scores = m["scores"] + (
        [r for r in d["scores"] if r["model"] not in ("ridge", "boosted trees")] if d else []
    )
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    hs = sorted({r["horizon_s"] for r in scores})
    names = [n for n in ("boosted trees", "GRU on order flow", "ridge", "CNN-LSTM on book", "imbalance only")
             if any(r["model"] == n for r in scores)]  # fmt: skip
    for k, n in enumerate(names):
        r = [next(q for q in scores if q["model"] == n and q["horizon_s"] == h) for h in hs]
        off = (k - len(names) / 2) * 0.07
        errbar(ax[0], np.arange(len(hs)), [q["ic"] for q in r], COLOR[n], n, off)
        errbar(ax[1], np.arange(len(hs)), [q["r2"] for q in r], COLOR[n], n, off)
    for a, t in zip(ax, ("Out-of-fold IC", "Out-of-fold R² against a zero forecast")):
        a.axhline(0, color=MUTED, lw=0.8)
        a.set_xticks(range(len(hs)), [f"{h:g} s" for h in hs])
        a.set(title=t, xlabel="horizon")
    ax[0].legend()
    fig.tight_layout()
    save(fig, "03_models")


def decay() -> None:
    m = get("07_latency")
    if not m:
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    series = {
        "boosted trees, refit per latency": (BLUE, "-"),
        "boosted trees, trained at zero latency": (BLUE, "--"),
        "latency-conditioned net": (AQUA, "-"),
        "ridge, refit per latency": (ORANGE, "-"),
    }
    for a, h in zip(ax, (0.5, 1.0, 10.0)):
        for n, (c, ls) in series.items():
            r = [q for q in m["scores"] if q["model"] == n and q["horizon_s"] == h]
            e = [q["ic"]["estimate"] for q in r]
            a.plot(range(6), e, color=c, ls=ls, marker="o", label=n)
            if ls == "-" and n.startswith("boosted"):
                a.fill_between(range(6), [q["ic"]["lo"] for q in r], [q["ic"]["hi"] for q in r],
                               color=c, alpha=0.15, lw=0)  # fmt: skip
        a.axhline(0, color=MUTED, lw=0.8)
        a.set_xticks(range(6), LATS)
        a.set(title=f"{h:g} s horizon", xlabel="execution latency")
    ax[0].set_ylabel("information coefficient")
    ax[2].legend()
    fig.suptitle("Signal decay: what is still predictable once the order arrives", x=0.01, ha="left",
                 fontweight="bold")  # fmt: skip
    fig.tight_layout()
    save(fig, "04_signal_decay")


def ablation() -> None:
    m = get("08_ablation")
    if not m:
        return
    rows = [r for r in m["variants"] if not r["variant"].startswith("full")]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    for a, key in zip(ax, ("no latency", "1 s latency", "all")):
        for i, r in enumerate(rows[::-1]):
            v = r[key]["mse_increase"]
            sig = v["lo"] > 0 or v["hi"] < 0
            a.plot([v["lo"], v["hi"]], [i, i], color=BLUE if sig else MUTED, lw=2)
            a.plot(
                v["estimate"], i, "o", color=BLUE if sig else "white", mec=BLUE if sig else MUTED
            )
        a.axvline(0, color=MUTED, lw=0.8)
        a.grid(axis="y", visible=False)
        a.set(title={"all": "all latencies"}.get(key, key), xlabel="increase in MSE when removed")
    ax[0].set_yticks(range(len(rows)), [r["variant"] for r in rows[::-1]])
    fig.suptitle("Ablations of the latency-conditioned ensemble (filled: 95% interval excludes zero)",
                 x=0.01, ha="left", fontweight="bold")  # fmt: skip
    fig.tight_layout()
    save(fig, "05_ablation")


def calibration() -> None:
    m, f = get("07_latency"), get("06_fi2010")
    if not m:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for h, c in ((1.0, BLUE), (10.0, ORANGE)):
        r = next(q for q in m["calibration"] if q["horizon_s"] == h and q["latency_s"] == 0)
        ax[0].plot([b["sd"] for b in r["reliability"]], [b["rmse"] for b in r["reliability"]],
                   color=c, marker="o", label=f"{h:g} s")  # fmt: skip
        q = [float(k) for k in r["coverage"]]
        ax[1].plot(
            q,
            list(r["coverage"].values()),
            color=c,
            marker="o",
            label=f"{h:g} s, predicted variance",
        )
        ax[1].plot(
            q,
            list(r["coverage_const"].values()),
            color=c,
            ls="--",
            label=f"{h:g} s, constant variance",
        )
    lim = ax[0].get_xlim()
    ax[0].plot(lim, lim, color=MUTED, lw=1, ls=":")
    ax[0].set(xlabel="predicted standard deviation", ylabel="realised RMSE",
              title="Uncertainty quintiles")  # fmt: skip
    ax[0].legend(title="horizon")
    ax[1].plot([0.5, 0.95], [0.5, 0.95], color=MUTED, lw=1, ls=":")
    ax[1].set(xlabel="nominal", ylabel="observed", title="Interval coverage")
    ax[1].legend()
    fig.tight_layout()
    save(fig, "06_calibration")
    if f:
        hs = sorted({r["horizon"] for r in f["scores"]})
        names = list(dict.fromkeys(r["model"] for r in f["scores"]))
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for k, n in enumerate(names):
            v = [
                next(r["f1"] for r in f["scores"] if r["model"] == n and r["horizon"] == h)
                for h in hs
            ]
            ax.bar(np.arange(len(hs)) + (k - 2) * 0.16, v, 0.145, label=n,
                   color=(GRID, ORANGE, BLUE, MAGENTA, YELLOW)[k])  # fmt: skip
            for x, val in zip(np.arange(len(hs)), v):
                ax.text(
                    x + (k - 2) * 0.16,
                    val + 0.01,
                    f"{val:.2f}",
                    ha="center",
                    fontsize=6.5,
                    color=MUTED,
                )
        ax.set_xticks(range(len(hs)), [f"{h} events" for h in hs])
        ax.set(ylabel="macro F1", title="FI-2010, three held-out days", ylim=(0, 1))
        ax.legend(ncols=2, loc="upper left")
        ax.grid(axis="x", visible=False)
        save(fig, "07_fi2010")


def costs() -> None:
    if not get("11_policies") or not get("14_policies_trees"):
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for a, (name, src) in zip(
        ax, (("latency-conditioned net", "11_policies"), ("boosted trees", "14_policies_trees"))
    ):
        m = get(src)
        rows = [r for r in m["policies"] if r["latency_s"] == 0.001]
        x = np.arange(len(rows))
        for k, (key, sign, c, lab) in enumerate(
            (
                ("pnl_at_arrival_mid", 1, BLUE, "forecast value at the mid"),
                ("spread_cost", -1, ORANGE, "spread paid"),
                ("fees", -1, YELLOW, "fees"),
                ("net_pnl", 1, INK, "net"),
            )
        ):
            v = np.array([100 * sign * r[key] / r["shares"] if r["shares"] else 0 for r in rows])
            a.bar(x + (k - 1.5) * 0.2, v, 0.18, color=c, label=lab)
            for xi, val in zip(x, v):
                a.text(xi + (k - 1.5) * 0.2, val + (0.06 if val >= 0 else -0.06), f"{val:.1f}", ha="center",
                       va="bottom" if val >= 0 else "top", fontsize=6.5, color=MUTED)  # fmt: skip
        a.axhline(0, color=MUTED, lw=0.8)
        a.set_xticks(x, [f"{r['policy']}\n{r['shares']:,.0f} shares" for r in rows])
        a.grid(axis="x", visible=False)
        a.set_title(name)
    ax[0].set_ylabel("cents per share, 1 ms latency")
    ax[1].legend(loc="lower right")
    fig.suptitle("Where the money goes", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "08_transaction_costs")


def pnl() -> None:
    m, f = get("11_policies"), get("final")
    if not m:
        return
    panels = [("Development day, evaluation blocks", m["pnl_paths"])]
    if f:
        panels.append(
            ("Test day", {r["policy"]: r["pnl_path"] for r in f["policies"]
                          if r["forecast"] == "net" and r.get("pnl_path")})
        )  # fmt: skip
    fig, ax = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.4), squeeze=False)
    for a, (t, paths) in zip(ax[0], panels):
        for n, v in paths.items():
            a.plot(np.arange(len(v)), v, color=COLOR[n], label=n)
        a.axhline(0, color=MUTED, lw=0.8)
        a.set(title=t, xlabel="minutes", ylabel="cumulative net P&L, USD")
        a.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "09_pnl")


def risk() -> None:
    m, mm = get("13_portfolio"), get("12_market_making")
    if not m or not mm:
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    rows = m["synthetic"]["rows"]
    for n, c in zip(("sample", "ledoit-wolf", "constant correlation", "eigenvalue clipping"),
                    (ORANGE, BLUE, AQUA, MAGENTA)):  # fmt: skip
        r = [q for q in rows if q["estimator"] == n]
        ax[0].plot(
            [q["t"] for q in r], [q["risk_vs_optimal"] for q in r], color=c, marker="o", label=n
        )
    ax[0].axhline(1, color=MUTED, lw=0.8)
    ax[0].set(xscale="log", xlabel="observations (40 assets)", ylabel="true risk / optimal risk",
              title="Minimum variance portfolios\n(synthetic)")  # fmt: skip
    ax[0].legend()
    v = m["var_backtest"]
    for k, a in enumerate((0.95, 0.99)):
        r = [q for q in v if q["alpha"] == a]
        ax[1].plot([100 * q["breach_rate"] for q in r], np.arange(len(r)) + 0.12 * (0.5 - k), "o",
                   color=(BLUE, ORANGE)[k], label=f"VaR {a:.0%}")  # fmt: skip
        ax[1].axvline(100 * (1 - a), color=(BLUE, ORANGE)[k], lw=1, ls=":")
    ax[1].set_yticks(range(4), [q["method"] for q in v[:4]])
    ax[1].grid(axis="y", visible=False)
    ax[1].set(
        xlabel="breaches, % of 10 s bars",
        title=f"VaR backtest, BX equal-weight book\nn = {v[0]['n']}",
    )
    ax[1].legend()
    s = mm["simulated"]["strategies"]
    for n, c in (("symmetric", ORANGE), ("avellaneda-stoikov", BLUE), ("exact", AQUA)):
        r = [q for q in s if q["strategy"] == n]
        ax[2].plot([q["sd"] for q in r], [q["mean"] for q in r], color=c, marker="o", label=n)
        for q in r:
            ax[2].annotate(f"γ={q['gamma']}", (q["sd"], q["mean"]), fontsize=6, color=MUTED,
                           xytext=(3, 3), textcoords="offset points")  # fmt: skip
    ax[2].set(
        xlabel="sd of terminal P&L",
        ylabel="mean",
        title="Market making frontier\n(simulated model)",
    )
    ax[2].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "10_risk_and_market_making")


def quoting() -> None:
    m = get("12_market_making")
    if not m:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
    rules = ("symmetric", "inventory skew", "skew + forecast")
    for k, (q, c) in enumerate((("pessimistic", ORANGE), ("exact", BLUE), ("optimistic", AQUA))):
        r = [next(x for x in m["quoting"] if x["rule"] == n and x["queue"] == q) for n in rules]
        errbar(ax[0], np.arange(3), [x["net_pnl_ci"] for x in r], c, q, (k - 1) * 0.12)
        ax[0].lines[-1].set_linestyle("none")
    for ln in ax[0].lines:
        ln.set_linestyle("none")
    ax[0].axhline(0, color=MUTED, lw=0.8)
    ax[0].set_xticks(range(3), rules)
    ax[0].set(ylabel="net P&L, USD (95%)", title="Quoting on BX by queue model, 1 ms")
    ax[0].legend()
    c = m["markout_curve"]
    ax[1].plot([q["horizon_s"] for q in c], [q["ticks"] for q in c], color=BLUE, marker="o")
    ax[1].axhline(0, color=MUTED, lw=0.8)
    ax[1].set(xscale="log", xlabel="seconds after fill", ylabel="mid move in our favour, ticks",
              title=f"Markout of maker fills (n = {m['maker_fills']})")  # fmt: skip
    fig.tight_layout()
    save(fig, "11_quoting")


def bench() -> None:
    m = get("benchmarks")
    if not m:
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for a, key, t in (
        (ax[0], "dense_window_sums", "Window sums at every event"),
        (ax[1], "sampled_features", "64 features at sampled rows"),
        (ax[2], "backtest", "Order book replay"),
    ):
        items = list(m[key].items())[::-1]
        v = [r["events_per_s"] for _, r in items]
        a.barh(range(len(v)), v, 0.6, color=[BLUE if "c++" in k else "#b9c4d0" for k, _ in items])
        a.set_yticks(range(len(v)), [k for k, _ in items])
        a.set(xscale="log", xlabel="events per second", title=t)
        a.set_xlim(min(v) / 2, max(v) * 8)
        for i, val in enumerate(v):
            a.text(
                val * 1.1,
                i,
                f"{val / 1e6:.2f} M/s" if val > 1e5 else f"{val / 1e3:.1f} k/s",
                va="center",
                fontsize=7,
            )
        a.grid(axis="y", visible=False)
    fig.suptitle(f"Throughput on {m['data']}, {m['events']:,} events (median of interleaved runs)",
                 x=0.01, ha="left", fontweight="bold")  # fmt: skip
    fig.tight_layout()
    save(fig, "12_benchmarks")


def final() -> None:
    d, f = get("03_baselines"), get("final")
    if not d or not f:
        return
    net = get("07_latency")
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for a, n in zip(ax, ("imbalance only", "ridge", "boosted trees", "latency-conditioned net")):
        if n in COLOR and n.startswith("latency"):
            r = [q for q in net["scores"] if q["model"] == n and q["latency_s"] == 0]
        else:
            r = [q for q in d["scores"] if q["model"] == n]
        t = [q for q in f["scores"] if q["model"] == n]
        errbar(a, np.arange(6), [q["ic"] for q in r], MUTED, "development, out of fold", -0.08)
        errbar(a, np.arange(6), [q["ic"] for q in t], BLUE, "test day", 0.08)
        a.axhline(0, color=MUTED, lw=0.8)
        a.set_xticks(range(6), [f"{q['horizon_s']:g}" for q in t])
        a.set(title=n, xlabel="horizon, s")
    ax[0].set_ylabel("information coefficient")
    ax[0].legend()
    fig.tight_layout()
    save(fig, "13_test_day")


def _iv(r: dict, k: int = 3) -> str:
    return f"{r['estimate']:.{k}f} [{r['lo']:.{k}f}, {r['hi']:.{k}f}]"


def tables() -> str:
    out = ["# Result tables", "", "Generated by `make report` from `results/*.json`.", ""]

    def table(title, head, rows):
        out.extend([f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
        out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
        out.append("")

    if m := get("01_cont_ofi"):
        table("Cont, Kukanov and Stoikov, 10 s bars",
              ["symbol", "bars", "R² OFI", "R² trades", "t(OFI)", "R² next bar"],
              [[r["symbol"], r["bars"], f"{r['r2_ofi']:.3f}", f"{r['r2_trades']:.3f}", f"{r['t_ofi']:.1f}",
                f"{r['r2_next']:.3f}"] for r in m["symbols"]])  # fmt: skip
    if m := get("02_queue_imbalance"):
        table("Gould and Bonart", ["symbol", "test n", "AUC", "MSR (coin 0.25)", "median spread"],
              [[r["symbol"], r["test"], f"{r['auc']:.3f}", f"{r['msr']:.3f}", r["median_spread"]]
               for r in m["symbols"]])  # fmt: skip
    for name, title in (("03_baselines", "Walk-forward, tabular models"), ("05_deep", "Walk-forward, with networks"),
                        ("final", "Test day")):  # fmt: skip
        if m := get(name):
            table(title, ["model", "horizon s", "IC", "R²", "Holm p"],
                  [[r["model"], f"{r['horizon_s']:g}", _iv(r["ic"]), _iv(r["r2"], 4), f"{r['ic_p_holm']:.3f}"]
                   for r in m["scores"]])  # fmt: skip
    if m := get("06_fi2010"):
        table("FI-2010", ["horizon", "model", "accuracy", "macro F1", "Brier", "ECE"],
              [[r["horizon"], r["model"], f"{r['accuracy']:.3f}", f"{r['f1']:.3f}", f"{r['brier']:.3f}",
                f"{r['ece']:.3f}"] for r in m["scores"]])  # fmt: skip
    if m := get("08_ablation"):
        table("Ablations, MSE increase over the reference",
              ["variant", "IC, no latency", "no latency", "1 s latency", "all latencies", "CRPS, all"],
              [[r["variant"], f"{r['no latency']['ic']:.3f}", *(_iv(r[k]["mse_increase"], 4) for k in ("no latency", "1 s latency", "all")),
                _iv(r["all"]["crps_increase"], 4)] for r in m["variants"]])  # fmt: skip
    head = [
        "policy",
        "latency s",
        "shares",
        "at arrival mid",
        "spread",
        "fees",
        "net",
        "95%",
        "fill",
        "markout 10 s",
    ]

    def pol(r):
        return [r["policy"], f"{r['latency_s']:g}", f"{r['shares']:.0f}", f"{r['pnl_at_arrival_mid']:.0f}",
                f"{r['spread_cost']:.0f}", f"{r['fees']:.0f}", f"{r['net_pnl']:.0f}",
                f"[{r['net_pnl_ci']['lo']:.0f}, {r['net_pnl_ci']['hi']:.0f}]", f"{r['fill_ratio']:.2f}",
                f"{r['markout_10s']:.2f}"]  # fmt: skip

    for name, title in (("11_policies", "net forecast"), ("14_policies_trees", "tree forecast")):
        if m := get(name):
            table(
                f"Policies, {title}, development evaluation blocks (USD)",
                head,
                [pol(r) for r in m["policies"]],
            )
            table(f"Policy 3 ablation, {title}", ["variant", "latency s", "shares", "net", "change"],
                  [[r["variant"], f"{r['latency_s']:g}", f"{r['shares']:.0f}", f"{r['net_pnl']:.0f}", _iv(r["change"], 0)]
                   for r in m["ablation"]])  # fmt: skip
            table(f"Assumptions, {title}, 1 ms", ["assumption", "policy", "shares", "net"],
                  [[r["assumption"], r["policy"], f"{r['shares']:.0f}", f"{r['net_pnl']:.0f}"] for r in m["assumptions"]])  # fmt: skip
    if m := get("final"):
        table(
            "Policies, test day (USD)",
            ["forecast", *head],
            [[r["forecast"], *pol(r)] for r in m["policies"]],
        )
        table("Quoting, test day (USD)", ["rule", "queue", "shares", "net", "95%", "markout 10 s"],
              [[r["rule"], r["queue"], f"{r['shares']:.0f}", f"{r['net_pnl']:.0f}",
                f"[{r['net_pnl_ci']['lo']:.0f}, {r['net_pnl_ci']['hi']:.0f}]", f"{r['markout_10s']:.2f}"] for r in m["quoting"]])  # fmt: skip
    if m := get("12_market_making"):
        table("Quoting, development evaluation blocks (USD)", ["rule", "half-spread", "queue", "shares", "net", "95%", "markout 1 s"],
              [[r["rule"], r["half_spread"], r["queue"], f"{r['shares']:.0f}", f"{r['net_pnl']:.0f}",
                f"[{r['net_pnl_ci']['lo']:.0f}, {r['net_pnl_ci']['hi']:.0f}]", f"{r['markout_1s']:.2f}"] for r in m["quoting"]])  # fmt: skip
        table("Simulated market making", ["gamma", "strategy", "mean", "sd", "sd of inventory", "certainty equivalent"],
              [[r["gamma"], r["strategy"], f"{r['mean']:.2f}", f"{r['sd']:.2f}", f"{r['q_sd']:.2f}",
                f"{r['certainty_equivalent']:.2f}"] for r in m["simulated"]["strategies"]])  # fmt: skip
    if m := get("10_holdout"):
        table("Unseen instruments", ["model", "horizon s", "IC seen", "IC unseen"],
              [[r["model"], f"{r['horizon_s']:g}", _iv(r["ic_seen"]), _iv(r["ic_unseen"])] for r in m["instrument_holdout"]])  # fmt: skip
        table("Regimes", ["by", "bucket", "n", "horizon s", "ridge IC", "trees IC"],
              [[r["by"], r["bucket"], r["n"], f"{r['horizon_s']:g}", _iv(r["ridge"]), _iv(r["boosted trees"])]
               for r in m["regimes"]])  # fmt: skip
        table("Volatility regime transfer, trees", ["trained on", "tested on", "IC 1 s", "IC 10 s"],
              [[r["trained_on"], r["tested_on"], _iv(r["ic_1s"]), _iv(r["ic_10s"])] for r in m["regime_transfer"]])  # fmt: skip
    if m := get("benchmarks"):
        for key in ("dense_window_sums", "sampled_features", "backtest", "itch"):
            table(f"Benchmark: {key.replace('_', ' ')}", ["implementation", "median ms", "min ms", "M events/s", "repeats"],
                  [[k, f"{1e3 * r['median_s']:.2f}", f"{1e3 * r['min_s']:.2f}", f"{r['events_per_s'] / 1e6:.3f}", r["repeats"]]
                   for k, r in m[key].items()])  # fmt: skip
        table("Native per-event cost", ["layout", "read every", "mean ns", "p50", "p99", "p99.9", "allocations, 2nd half"],
              [[r["bench"], r["read_every"], r["mean_ns"], r["p50_ns"], r["p99_ns"], r["p999_ns"], r["allocations_second_half"]]
               for r in m["native"]])  # fmt: skip
        table("Peak memory", ["implementation", "after loading MB", "peak MB"],
              [[k, f"{v['after_loading_mb']:.0f}", f"{v['peak_mb']:.0f}"] for k, v in m["peak_memory"].items()])  # fmt: skip
    return "\n".join(out)


def build() -> None:
    style()
    for f in (
        replication,
        significance,
        models,
        decay,
        ablation,
        calibration,
        costs,
        pnl,
        risk,
        quoting,
        bench,
        final,
    ):
        f()
    Path("reports").mkdir(exist_ok=True)
    Path("reports/tables.md").write_text(tables() + "\n")
    print("reports/tables.md and", len(list(FIG.glob("*.png"))), "figures")
