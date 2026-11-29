# Progress

| phase | state | evidence |
|---|---|---|
| 1 data pipeline | done | reader equals an independent Python rebuild and TitanExchange byte for byte, also on real BX data |
| 2 features and baselines | done | four implementations agree exactly on window sums; `03`, `04` |
| 3 validation and replication | done | leakage checks and their own negative tests; `01`, `02`, `09`, `10` |
| 4 ML models | done, reduced budgets | `05` (CNN one seed), `06` FI-2010 (quarter of the training windows, k = 10 and 50) |
| 5 execution | done | C++ and Python replay agree on 250 random configurations per run; six planted bugs all caught |
| 6 latency-aware model | done, negative | `07`, `08`, `11`, `14` |
| 7 mathematical finance | done | HJB residual, KKT, scikit-learn and CVXPY cross-checks; `12`, `13` |
| 8 native performance, TitanExchange | done | `benchmarks`, `tests/test_titan.py` |
| 9 report, docs, CI | done | CI on macOS and Linux, sanitizers, TitanExchange job |

## Open

* A full Nasdaq day (3.5 GB and up) and more days: not downloaded, needs a decision.
* LOBSTER: loader only, sample page is gated.
* FI-2010 at the paper's training budget, horizons 20, 30 and 100, more seeds.
* Linux benchmarks and hardware counters.
* Synchronised primary-venue data, to separate lead-lag from prediction.
