# Validation

## Units of evidence

A row is not an observation. Rows 20 ms apart with 10 s labels share 99.8% of their label, and twelve
index products share one market. The development day gives 47 minutes of out-of-fold time, hence 47
blocks of 60 s; that is the sample size every interval uses. `test_block_bootstrap_coverage_with_overlapping_labels`
shows what the i.i.d. formula does instead: nominal 95% intervals covering less than half the time.

## Splits

`PurgedWalkForward`: four test blocks over the last 58% of the day, expanding training window, the
last 15% of each training span for validation (penalties, boosting rounds, early stopping, variance
scale). A training row is dropped when its longest label (60 s horizon at 1 s latency) plus a 5 s
embargo reaches the next block. `check_fold` asserts this on every fold of every experiment, and
`test_unpurged_random_split_manufactures_skill` shows a nearest-neighbour model reaching R² > 0.5 on
pure noise when the rule is broken.

Choices made on fold 0's test block (policy parameters) are judged on folds 1 to 3 only.

## The test day

2019-10-30 was converted and schema-checked, and nothing else, until the configuration was frozen.
`panel.load("test")` raises unless `make final` unlocked it, and every unlock is written to
`results/final_ledger.jsonl`. Universe, sampling, scaling, models and policy parameters all come from
the development day.

## Leakage tests

| check | catches |
|---|---|
| truncation: features at a row equal features of the file cut there | centred windows, backfilling |
| future noise: scrambling the future changes nothing before it | global scaling, sorting across time |
| labels start at `t + L` and end later | off-by-one label alignment |
| label invariance to books after `t + L + h` | labels that peek beyond their horizon |
| scaler fit ignores non-training rows | preprocessing leaks |
| implausible correlation | label columns among the features |

Each check is itself tested on a deliberately broken input.

## Controls

* **Noise features** (persistent AR(1)): out-of-fold IC and univariate tests must be empty.
* **Random directions**: random linear scores on noise features reject at the nominal rate. The same
  on the *real* features rejects most of the time, because a random mix of informative features is
  informative with a random sign. That is why models fit to time-shifted labels show "significant"
  ICs of both signs, and why the right reading of that control is that the mean is near zero and the
  largest value is far below the real model's.
* **Planted leak**: one feature replaced by noise plus a fraction of the future, at three strengths.
  Shows how large an effect has to be before this setup sees it.
* **Synthetic market**: the full pipeline on generated ITCH with a latent drift of known strength.

## Multiplicity

Tables report Holm-adjusted p-values over all models and horizons shown, FDR for the univariate
screen, and bootstrap max-T for strategies. Bootstrap p-values cannot go below 1/2001, so with 36
comparisons the smallest Holm value is 0.018; it is a floor, not an estimate.

Choices made by hand along the way are not in any correction. The important ones are listed in
`limitations.md`.

## Calibration

Coverage of central intervals, CRPS and NLL against a constant-variance forecast with the same means,
and rank correlation between predicted deviation and absolute error.

Split boundaries use integer nanosecond timestamps. Moving identical observations from relative
time to Unix epoch time preserves membership, including rows at the end of the last test fold.
