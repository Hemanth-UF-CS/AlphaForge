# Architecture

```
 ITCH 5.0 (plain, gzip, truncated gzip)      TitanExchange book builder
            |                                           |
   cpp/itch_reader (std::map books)        integrations/titan_exporter
            |                                           |
            +-------------- AFMD v1 file ---------------+     LOBSTER csv   FI-2010 txt
                                 |                                |             |
                       data/afmd: Parquet per symbol, manifest, schema checks   |
                                 |                                              |
        features/sampling (which rows)   cpp/features (64 features)             |
                                 |                                              |
                  experiments/panel: X, Y[horizon, latency], timing             |
                                 |                                              |
      validation/splits (purged walk-forward)  models/ (tabular, nets)  <-------+
                                 |
              out-of-fold mean, variance per horizon and latency
                                 |
        cpp/backtest (replay) <- policies <- tuned on the first block only
                                 |
        validation/bootstrap, multiple -> experiments/tracker -> results/*.json
                                 |
                       experiments/report -> reports/
```

## Decisions worth arguing about

**Integers until the last division.** Prices are in 1e-4 dollars, sizes in shares, and everything
summed over a window is an integer. Four implementations (Python, NumPy, two in C++) can then be
compared with `==`, and cash in the backtester balances to the unit. Floating point appears only in
final ratios and in forecasts. The C++ is built with `-ffp-contract=off` so ARM and x86 agree there
too.

**Two implementations of anything that could be subtly wrong.** The reader is checked against an
independent Python rebuild and against TitanExchange; features against plain Python; the replay engine
against a Python version written from the prose specification. Hypothesis generates books no market
would produce, which is where off-by-one errors in windows and queues live.

**The panel carries labels for every latency.** `y[n, horizon, latency]` is the mid move from `t + L`
to `t + L + h`. Latency is a property of the question, not of the model, so every model can be asked
about every latency and purging always uses the widest span (61 s).

**Files, not services.** Parquet plus a manifest of checksums; DuckDB reads it directly for
descriptive queries. Experiments are TOML files, results are JSON files that name their data
checksums, commit and package versions.

**A small native reader even though TitanExchange is faster.** This repository has to work alone, and
a map-based reader of 300 lines is easy to verify. At the sizes used here gzip decoding dominates.
TitanExchange stays the fast path and the second opinion.

## Layout

| path | contents |
|---|---|
| `cpp/` | ITCH reader, features, replay engine, bindings, native benchmark |
| `src/alphaforge/data` | schema, AFMD, Parquet store, LOBSTER, FI-2010, synthetic ITCH |
| `src/alphaforge/features` | reference and NumPy features, sampling rule, labels |
| `src/alphaforge/stats` | OLS with HAC, ridge, lasso, logistic, PCA, Kalman, GARCH, RV |
| `src/alphaforge/models` | tabular models, networks, latency ensemble, calibration |
| `src/alphaforge/validation` | splits, block bootstrap, multiplicity, leakage checks, scores |
| `src/alphaforge/backtest` | Python replay engine, analysis |
| `src/alphaforge/finance` | market making, covariance, portfolios, risk |
| `src/alphaforge/experiments` | one function per experiment, tracker, report |
| `configs/` | data sources, one file per experiment |
| `results/` | recorded metrics; `reports/` figures and tables drawn from them |

## Memory

Parquet is read one symbol at a time, AFMD is streamed in chunks of 100k records, the panel of a day
is 125k rows of 64 float32. Inference batches are capped at 256 windows and the GPU allocator is
limited: the first CNN run used 4096-window validation batches and pushed an 8 GB machine into swap,
which is how that limit came about.
