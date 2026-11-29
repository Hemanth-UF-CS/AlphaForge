# Resume bullets

Every number is in `results/` (files named after each line).

* Built a quant research engine (Python, C++20) with streaming order book features at 9.6M events/s (167x
  Python, 8x NumPy, zero steady-state allocations) and a deterministic queue-position replay engine,
  verified against independent Python implementations and byte-for-byte against my TitanExchange ITCH
  book builder. *(benchmarks, tests)*
* Designed leakage-free evaluation (purged walk-forward, block bootstrap, Holm and max-T corrections,
  noise controls) on 234k observations of 12 Nasdaq BX instruments; a once-only held-out day three months
  later confirmed sub-second order book signals (IC 0.24 to 0.29 at 1 s or less). *(03, 09, final)*
* Measured what survives execution: predictive power falls by 60 to 70% at 100 ms latency and covers
  about 28% of spread and fees, so none of three trading policies was profitable; replicated Cont
  et al. (mean R² 0.54 for order flow vs 0.03 for trades) and the exact Avellaneda-Stoikov control
  solution. *(01, 07, 11, 12, 14, final)*
