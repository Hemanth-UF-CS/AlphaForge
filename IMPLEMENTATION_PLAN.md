# Plan

Question: do microstructure signals carry information that survives costs, latency and adverse
selection, and which modelling choices actually matter for that?

## Data

| source | use | note |
|---|---|---|
| Nasdaq BX ITCH 2019-07-30, 09:30-10:52 | development: features, models, all choices | first 124 MiB of a 391 MB file |
| Nasdaq BX ITCH 2019-10-30, 09:30-11:18 | final test, one evaluation | same, symbols fixed on the first day |
| FI-2010 | DeepLOB replication | event time only, 10 days, 5 stocks |
| Zero-intelligence ITCH | tests, demo, negative controls | generated |
| LOBSTER | loader only | not downloaded, access is gated |

Full Nasdaq days are 3.5 GB and more. BX is thinner but a capped download reaches 82 and 108
minutes of trading instead of 12.

## Rules fixed before modelling

- The test day is read by one command, `make final`, after the configuration is frozen.
- Symbols, sampling rule, horizons, latencies and fees are fixed in `configs/` on the first day.
- Within the development day: chronological, purged by the longest label span, embargoed.
- Scalers, winsor limits, thresholds and calibration are fit on training folds only.
- Inference uses blocks of clock time, never individual events.
- Every model is compared with ridge on the same rows; every table states how many comparisons
  were made.

## Phases

1. ITCH/LOBSTER/FI-2010 ingestion, AFMD, Parquet store, provenance, schema checks
2. Features (Python, NumPy, C++), statistical baselines
3. Validation toolkit, leakage tests, Cont and Gould-Bonart replications
4. Trees, GRU, CNN-LSTM, FI-2010, calibration
5. Replay backtester (C++ against Python), policies, accounting
6. Latency-conditioned multi-horizon model, ablations, signal decay
7. Avellaneda-Stoikov, covariance, portfolios, VaR and CVaR
8. Native benchmarks, TitanExchange bridge
9. Report, docs, CI, audit
