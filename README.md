# AlphaForge

Does order book information survive costs, latency and adverse selection? This is a research engine for
answering that with market data, and the answer it gave: order flow and queue state predict sub-second
moves strongly, two thirds of it is gone after 100 ms, and what remains covers about a quarter of the cost
of trading on it.

[Research report](RESEARCH_REPORT.md) · [all tables](reports/tables.md) ·
[mathematics](docs/mathematical-foundations.md) · [limitations](docs/limitations.md)

![signal decay](reports/figures/04_signal_decay.png)

## Findings

| | |
|---|---|
| Replication, Cont et al. | OFI explains 54% of 10 s mid variance, trades 3%; 0.6% of the *next* bar |
| Prediction, 1 s | IC 0.36 (trees), 0.28 (ridge) out of fold; 0.24 and 0.24 on a day three months later, evaluated once |
| Latency | IC at 1 s horizon: 0.36 at 0, 0.24 at 1 ms, 0.14 at 100 ms, 0.02 at 1 s |
| Networks | order-flow inputs beat raw books by a wide margin; trees win up to 1 s, the order-flow GRU at 10 s |
| Latency-conditioned ensemble | no better than refit trees; conditioning fixes the size of forecasts, not their ranking |
| Economics | 0.8 cents a share at the mid against 3.0 of spread and fees; no policy profitable on either day |

Data: the first 82 and 108 trading minutes of two Nasdaq BX days, 12 instruments. One thin venue, two
mornings; see the limitations before quoting any of this.

## What is in here

* **Data**: ITCH 5.0 (streaming, gzip), LOBSTER, FI-2010 and synthetic ITCH into one schema, Parquet with
  checksummed manifests. [AFMD](docs/market-data-interface.md), a versioned file interface that
  [TitanExchange](https://github.com/Hemanth-UF-CS/TitanExchange) can also write, with identical bytes.
* **Features**: 64 causal microstructure features, streaming C++, checked bit for bit against Python and NumPy.
* **Validation**: purged walk-forward, time-block bootstrap, Holm/BH/max-T, executable leakage checks, noise and
  positive controls, a locked test day.
* **Models**: ridge, lasso, PCA, logistic, Kalman, GARCH, boosted trees, GRU, DeepLOB, a latency-conditioned
  heteroscedastic ensemble.
* **Execution**: deterministic replay with latency, exact L3 queue position, three fill models, integer accounting,
  and a Python twin that must produce the same fills.
* **Finance**: Avellaneda-Stoikov with the exact solution, covariance shrinkage, cost-aware convex portfolios, VaR/CVaR.

## Run it

```
make setup      # .venv, dependencies, native module (needs CMake, a C++20 compiler, zlib)
make test       # no data needed
make demo       # ITCH bytes to P&L on generated data, under a minute
make data       # 305 MB, checksummed
make reproduce benchmark report
```

macOS ARM64 and Linux x86-64 run in CI. Peak memory stays under 2 GB. No Docker, CUDA or paid services.

## Layout

`cpp/` native code · `src/alphaforge/` library and experiments · `configs/` inputs · `results/` recorded metrics with
provenance · `reports/` figures and tables drawn from them · `docs/` · `integrations/titan_exporter/`

Market data is not redistributed. MIT license. Research code: no live trading, no broker connection, not investment advice.
