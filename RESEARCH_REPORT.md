# From Market Microstructure to Execution: Evaluating Latency-Aware Multi-Horizon Alpha Under Transaction Costs and Predictive Uncertainty

## Summary

Order book state on Nasdaq BX predicts mid moves over the next second: out-of-fold IC 0.36 for boosted
trees and 0.28 for ridge on the development day, 0.24 for both on a day three months later that was
evaluated once. About two thirds of that is gone if the order arrives 100 ms after the signal, and nearly all at one
second. The forecast is worth 0.8 cents a share at the mid at 1 ms latency, against 2.7 cents of spread and 0.3
of fees. No trading policy made money on either day. Cost, uncertainty, latency and inventory terms
reduce losses mainly by trading less; not trading beats all of them.

A network conditioned on latency, the model this project set out to study, lost to boosted trees refit
per latency on the development day and tied with them on the test day. Conditioning on latency does
not improve ranking at all; it fixes the size of the forecast, which is what a cost comparison needs.
Predicted variance was no better than a constant on the development day beyond one second, and clearly
better on the test day.

Numbers below come from `results/`; every table is in `reports/tables.md`.

## 1. Question and design

Does order book information survive costs, latency and adverse selection, and which modelling choices
matter for that? Data, splits, controls and corrections are described in `docs/validation-methodology.md`
and the execution rules in `docs/execution-model.md`. In short:

* Development: BX ITCH, 2019-07-30, 09:31 to 10:52, 12 instruments, 125,461 rows. Test: 2019-10-30,
  09:31 to 11:17, 108,200 rows, same instruments, locked until the end.
* 64 causal features. Labels: mid move in ticks from `t+L` to `t+L+h` for `h` in 0.5 to 60 s and `L`
  in 0 to 1 s.
* Four purged walk-forward blocks. Inference on 60 s blocks of time with all instruments together (47 blocks
  out of fold, 107 on the test day). Brackets are 95% bootstrap intervals.

**What is replication and what is not.** Sections 2 and 3 replicate published estimators. Section 5 uses a
published architecture with a reduced budget. Section 6 combines known components; no novelty is claimed
for any of them.

## 2. Order flow explains price moves (Cont, Kukanov, Stoikov)

In 10 s bars, OFI explains 54% of mid variance on average, trade imbalance 2.8%; all twelve slopes are
significant with Newey-West errors. The relation is contemporaneous: the next bar's R² averages 0.6%.
Impact falls with depth with exponent 1.33 (se 0.20); the paper's theory says 1, and 1.33 is 1.6 standard
errors away. GDX, a deep book whose price barely moves, is the outlier that steepens it.

![replication](reports/figures/01_replication.png)

## 3. Queue imbalance predicts the next move (Gould, Bonart)

Held-out AUC averages 0.63, and the squared error beats a coin by 0.0225 [0.0201, 0.0249]. It ranges from 0.80
(XLU, XLV, deep queues) to below 0.5: in TQQQ the sign is *reversed* (AUC 0.34) and AAPL and SPY are at
chance. The paper's split between large- and small-tick stocks does not appear as a relation with spread here
(rank correlation -0.02). On a thin secondary venue the touch often holds one small order, and a lone
improving quote tends to be withdrawn.

## 4. Which features and models

![features](reports/figures/02_feature_significance.png)
![models](reports/figures/03_models.png)

Forty of 128 single-feature tests pass a 10% FDR on the first training block. The two strongest families are
queue imbalance (positive) and past returns over 100 ms to 1 s (negative): the mid reverts after a book is
thinned out and refilled. Much of what is predictable here is the venue's own recovery.

| model, 1 s horizon | IC | R² |
|---|---|---|
| boosted trees | 0.358 [0.339, 0.375] | 12.8% |
| GRU on order flow (3 seeds) | 0.336 [0.323, 0.349] | 11.2% |
| GRU on features (3 seeds) | 0.304 [0.292, 0.315] | 9.2% |
| ridge | 0.277 [0.264, 0.290] | 7.7% |
| CNN-LSTM on the raw book (1 seed) | 0.216 [0.198, 0.233] | 2.9% |
| queue imbalance alone | 0.200 [0.186, 0.214] | 4.0% |
| OFI (10 s) alone | -0.014 [-0.037, 0.005] | -0.2% |

* OFI, which explains half of the past, says nothing on its own about the future here.
* Order-flow inputs beat book inputs by a wide margin for networks, in line with Kolm et al.
* Trees win up to 1 s; at 10 s the order-flow GRU is better (R² 4.1% against 2.2%) and the average of trees
  and networks better still (5.0%).
* Beyond 30 s nothing has an R² distinguishable from zero.

**Unseen instruments.** Trained on nine and tested on three others, the 1 s IC drops from 0.277 to 0.232 for ridge
and from 0.358 to 0.259 for trees. Trees' advantage is largely instrument-specific.
**Regimes.** ICs are higher in volatile minutes (trees, 1 s: 0.33, 0.42, 0.38 by tercile). Trees trained on
calm rows and tested on volatile ones keep 0.33; the other way round, 0.24.
**Volatility.** EWMA with a five-minute half-life has the best QLIKE on 9 of 12 instruments, GARCH(1,1) on 3.

## 5. FI-2010

Seven days to train, three to test, decimal-precision data, 100-event windows, every fourth training
window, at most six epochs, one seed.

| horizon | model | accuracy | macro F1 | Brier | ECE |
|---:|---|---:|---:|---:|---:|
| 10 | class frequencies | 0.708 | 0.276 | 0.475 | 0.111 |
| 10 | logistic on snapshot + flow | 0.714 | 0.375 | 0.435 | 0.093 |
| 10 | boosted trees on snapshot + flow | 0.723 | 0.518 | 0.383 | 0.033 |
| 10 | DeepLOB on book | 0.820 | 0.681 | 0.265 | 0.037 |
| 10 | GRU on order flow | 0.845 | 0.749 | 0.231 | 0.021 |
| 50 | class frequencies | 0.274 | 0.143 | 0.680 | 0.075 |
| 50 | logistic on snapshot + flow | 0.686 | 0.681 | 0.482 | 0.139 |
| 50 | boosted trees on snapshot + flow | 0.757 | 0.746 | 0.360 | 0.033 |
| 50 | DeepLOB on book | 0.764 | 0.745 | 0.335 | 0.025 |
| 50 | GRU on order flow | 0.824 | 0.814 | 0.261 | 0.018 |

![fi2010](reports/figures/07_fi2010.png)

This is not a reproduction of DeepLOB's reported numbers (about 84% accuracy at 10 events): the training budget
is a fraction of the paper's. The order-flow GRU with 26k weights beats the 144k-weight CNN-LSTM at that budget.

## 6. Latency

![decay](reports/figures/04_signal_decay.png)

Trees refit for each latency, 1 s horizon, development day: IC 0.358 at zero, 0.304 at 100 µs, 0.24 at 1 ms,
0.135 at 100 ms, 0.023 at 1 s. The loss between 0 and 1 ms is already a third. A signal that is worth
something at 100 µs and not at 100 ms is a race, and a single-venue dataset cannot tell prediction from
another venue's book arriving first.

**Conditioning fixes scale, not rank.** Trees trained at zero latency and asked about 1 s keep their IC (0.047
against 0.023 for refitted ones) but their R² is -10.7%: the forecasts are far too large. The paired MSE gain from
refitting is 0.045 [0.041, 0.050].

**The latency-conditioned network.** One ensemble for all latencies, mean and variance per horizon. Against refitted
trees its MSE is worse at 1 s horizon at every latency (zero: 0.031 [0.025, 0.037]) and level at 10 s. It
reached 0.277 at zero latency, ridge's level.

![calibration](reports/figures/06_calibration.png)

**Uncertainty.** On the development day predicted variance beats a constant in likelihood up to 1 s (1.026
against 1.055) and loses beyond 5 s, where it overfits. Rank correlation between predicted deviation and absolute error is
0.06 to 0.12. Epistemic variance is under 2% of the total: ensemble members agree on the wrong answer.

### Ablations

![ablation](reports/figures/05_ablation.png)

| removed | effect on MSE (h up to 10 s) |
|---|---|
| latency conditioning | **better** at zero latency (-0.0066 [-0.0080, -0.0053]), worse at 1 s (+0.0182 [0.0166, 0.0199]) and overall (+0.0049 [0.0036, 0.0063]) |
| sharing across horizons | slightly better without (-0.0015 [-0.0026, -0.0004] at zero latency) |
| predicted variance | no change in MSE; CRPS worse by 0.0069 [0.0042, 0.0101] |
| ensembling (5 to 1) | worse, +0.0016 [0.0005, 0.0026] |
| past returns and volatility | worse, +0.0092 [0.0067, 0.0117] at zero latency |
| queue imbalance | worse, +0.0079 [0.0061, 0.0094] at zero latency |
| depth beyond the touch | worse, +0.0041 [0.0028, 0.0054] at zero latency |
| order flow | worse, +0.0039 [0.0019, 0.0058] at zero latency |
| event-time windows | worse, +0.0032 [0.0020, 0.0042] at zero latency |
| cancellations and activity | no detectable effect |

At 1 s latency almost no feature group matters: there is little left to predict. Multi-horizon sharing does not
help. (The last six rows compare three-member ensembles with a three-member reference.)

## 7. Trading

Policies choose a position of at most 200 shares from the same forecasts, tuned on the first walk-forward block and
judged on the other three (35 minutes). Orders are immediate-or-cancel at the touch, $0.0030 a share.

![costs](reports/figures/08_transaction_costs.png)
![pnl](reports/figures/09_pnl.png)

Development day, tree forecasts, 1 ms, USD:

| policy | shares | value at arrival mid | spread | fees | net |
|---|---:|---:|---:|---:|---|
| 1 prediction | 198,306 | +1,598 | 5,350 | 595 | -4,347 [-5,630, -3,093] |
| 2 cost-adjusted | 12,700 | +117 | 262 | 38 | -183 [-252, -116] |
| 3 full | 14,722 | +173 | 349 | 44 | -220 [-317, -138] |

* **No setting was convincingly profitable even in tuning.** Of 30, 25 and 225 settings, a single one of policy 1 (tree
  forecasts) had a positive tuning P&L, $2, and it lost $4,347 out of sample. Selection required
  at least 24 fills, because never trading scores zero and would win.
* **The forecast has value before friction.** Policy 1 earns $1,598 at the arrival mid; the same trader with a
  time-shifted forecast earns 209 with a standard deviation of 261 over 20 draws. That value covers 27% of
  spread and fees.
* **Policy 2 against policy 1**: +4,164 [2,923, 5,430], from 94% fewer shares. **Policy 3 against policy 2**: -37
  [-132, 45] with trees and +105 [52, 164] with the network. Not a consistent improvement.
* **Terms of policy 3** (trees, 1 ms, change when removed): cost -52,778, latency awareness -1,237 [-1,580, -962], inventory
  -355 [-488, -241], uncertainty -185 [-267, -111]. Each reduces loss; each also reduces trading. At 100 ms and beyond the
  full policy stops trading altogether, which is the right answer.
* **Assumptions**: without fees everything still loses. Letting orders slip two ticks, or sending them
  unprotected, makes it worse; unprotected orders lose 13 times as much for policy 1 because they reach
  stub quotes.

### Quoting

Post-only quotes with a 2 to 3 tick half-spread lose on all rules and all three queue models (exact model:
symmetric -677 [-1,219, -87], inventory skew -411 [-754, -92], skew with forecast -326 [-587, -78]). Skew and forecast
each help in the point estimate, with intervals that include zero. Queue assumptions change the result by less than the
interval width. At 1 s after a fill the mid has moved 1.4 ticks *in favour*, by 10 s that is gone: the
refill again.

![quoting](reports/figures/11_quoting.png)

## 8. Test day

Models fit on July, policies with July's parameters, October evaluated once (`results/final_ledger.jsonl`).

![test day](reports/figures/13_test_day.png)

| 1 s horizon | development IC | test IC | test R² |
|---|---|---|---|
| boosted trees | 0.358 | 0.244 [0.210, 0.296] | 5.3% |
| latency-conditioned net | 0.277 | 0.247 [0.213, 0.301] | 6.0% |
| ridge | 0.277 | 0.242 [0.210, 0.292] | 5.6% |
| queue imbalance alone | 0.200 | 0.148 [0.132, 0.174] | 2.1% |

* Up to 1 s everything survives, significant after Holm correction.
* Trees lose their lead: their IC falls by a third, ridge's by an eighth. At 5 s and beyond trees and the network have
  R² at or below zero, ridge does not. In UVXY and TVIX the trees' long-horizon IC is strongly negative (-0.28 and -0.33 at 30 s).
* Decay repeats: trees at 1 s horizon, 0.244 at zero, 0.166 at 1 ms, 0.076 at 100 ms, -0.003 at 1 s. Here
  the network is ahead of trees at 1 ms and later (0.180, 0.099), with overlapping intervals.
* Predicted variance is useful on the new day: CRPS 0.525 against 0.559 for a constant at 0.5 s, better at every horizon, rank
  correlation 0.38. Intervals are too narrow (92% coverage at 95%).
* Every policy and quoting rule loses; none has a max-T p-value for positive profit below 1.0. Tree policy 1 earns
  $9,818 at the mid and pays $34,991. Policy 3 loses least among those that trade.

## 9. Controls

* **Pure noise features**: no univariate discovery among 128 tests; out-of-fold ICs between -0.03 and 0.01. Raw
  5% tests reject 8.6% of the time, so single-feature p-values are mildly optimistic.
* **Random directions**: on noise features 4.5% of 200 random scores are significant at 5%. On the real features 83% are,
  with mean IC -0.004 and standard deviation 0.063.
* **Shifted labels**: ridge fits are individually significant 29% of the time with a mean IC under 0.02 in size and a maximum of
  0.086. The line above explains it: a fit to wrong labels is a random direction. The real model's 0.28 is
  well outside.
* **Planted leak**: strength 0.1: MSE gain 0.0010 [-0.0002, 0.0022]; strength 0.2: MSE gain 0.0068 [0.0045, 0.0094]; strength 0.5: MSE gain 0.0342 [0.0264, 0.0413]. The weakest is not detected, so effects of that size are below what 47 blocks can see.
* **Synthetic market with a persistent latent drift**: signed volume has IC scattered around zero without drift and 0.07 to 0.15 at
  10 to 30 s with full drift, but only 4 of 12 tests pass 5%. The power of 24 minutes of data to see an IC of 0.1 is low,
  which is also a statement about the main results beyond 10 s.

## 10. Mathematical finance (synthetic unless stated)

![risk](reports/figures/10_risk_and_market_making.png)

* **Avellaneda-Stoikov.** At γ = 0.1 inventory quoting halves the standard deviation of a symmetric quoter (6.4 against 12.6)
  for 6% less mean. The exact solution dominates the closed form for larger γ: at 0.5, mean 57.2 against 42.8 with
  a similar deviation, certainty equivalent 49.2 against 36.3.
* **Covariance.** 40 assets, 50 observations: the sample minimum variance portfolio is 2.2 times as risky as optimal while
  claiming 20% of its realised risk. Eigenvalue clipping 1.17, constant correlation 1.25, Ledoit-Wolf 1.31. Clipping
  stops being the best at 400 observations, where it is biased.
* **Cost-aware optimisation.** Charging the true cost halves turnover and gives the best net utility; ignoring it has a slightly
  higher net mean (0.0859 against 0.0840) at more risk. Charging one period's cost for a signal that lasts ten is too much, a known limit of the
  one-period problem.
* **Real ten-second returns**: minimum variance halves the volatility of an equal-weight book out of sample (0.57 against 1.15 bp);
  differences between estimators at 228 observations are within noise. Rolling VaR methods pass
  Kupiec and Christoffersen on 359 bars, a weak test.

## 11. Performance

Window features at 9.6 M events/s: 167x incremental Python, 8x NumPy. Replay 580x its Python reference with identical
fills. Details and a negative result on memory layout in `docs/performance-analysis.md`.

![benchmarks](reports/figures/12_benchmarks.png)

## 12. Limitations

The full list is in `docs/limitations.md`. The ones that bound the conclusions: one thin venue, two partial
mornings, twelve correlated instruments; a mid that reverts for reasons that are not information about value; replay without
reaction; hand-made choices that no correction covers.

Three mistakes found along the way changed results and are recorded because they say something about the process:

1. Early stopping on β-NLL, which is not a proper score. A test on synthetic variances failed; every
   dependent experiment was rerun.
2. Unprotected orders on a thin book. A handful of stub-quote fills decided every comparison in the first version.
   Changed after seeing development results and before opening the test day.
3. A shifted-label control read naively suggested broken inference. The random-direction controls were added to
   find out.

## 13. Reproduction

```
make setup && make test          # no data needed
make demo                        # synthetic, under a minute
make data                        # 305 MB of downloads, checksummed
make reproduce                   # about 90 minutes on an M3, GPU for 05 and 06
make final                       # refuses if already run; pass --again to the CLI
make benchmark report
```

Everything on the CPU is deterministic for a fixed thread count. Network rows trained on MPS may differ in late digits.
