# Running at scale on Linux

Nothing in this file has been run by the author; it is the plan, with the knobs that exist.

* Build: `cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O3 -march=native"`.
  Keep `-ffp-contract=off` if results must match other machines.
* Data: a full Nasdaq day (3.5 to 5 GB gzip) streams through `convert_itch` in constant memory apart from
  open orders. Output is 216 bytes per kept event, so choose symbols. Raise `MAX_DOWNLOAD` in
  `data/prepare.py` deliberately.
* Many days: one process per day (`xargs -P`); panels are independent. Blocks then become days, and
  `block_ids` should use them.
* Parquet per symbol-day reads straight into DuckDB or Polars for descriptive work.
* Training: `device = "cuda"` in the config; `limit_memory` applies to MPS only. Set
  `torch.use_deterministic_algorithms(True)` if rows must match.
* Measuring: pin with `taskset`, set the performance governor, use `perf stat -d` for cache behaviour (the
  column-layout result above deserves it), and run `af_bench` with huge pages on and off.
