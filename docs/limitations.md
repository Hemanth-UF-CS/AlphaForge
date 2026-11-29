# Limitations

**Data.** Two partial mornings (82 and 108 minutes) of one secondary venue, twelve symbols, ten of
them funds that track a few indices. Intervals describe these mornings, not "markets". BX is not where
prices form: its books are thin and often wide, its mid reverts when they refill, and some of the
predictability measured here is that. Data from the primary venue or the NBBO would show less reversion
and a much smaller half-spread. Full Nasdaq days are 3.5 GB and more; the pipeline takes them, they
were not downloaded.

**Single-venue latency.** A signal on BX that lasts 10 ms may be Nasdaq's book arriving late. Without
other venues this cannot be separated from prediction proper.

**Sampling.** Rows follow touch changes at most every 20 ms, so the sample leans towards active
moments. Books wider than 20 ticks are excluded as reference prices by a rule chosen after looking at
development-day spreads.

**Inference.** 47 blocks on the development day. Percentile bootstrap intervals are approximate at that
size, and the univariate screen on noise rejects somewhat more than nominally. Regimes inside one
morning are not independent samples of regimes.

**Multiplicity.** Corrections cover comparisons within a table. They do not cover decisions made by
hand: the spread cap, the horizon and latency grids, the 24-fill and 100-fill floors in tuning, the
network sizes, and the change from unprotected to protected orders after seeing development results.
None of these were made with the test day in view.

**Labels.** Clipped at five standard deviations in training and scoring. P&L is not clipped.

**Networks.** Few epochs, one to three seeds, no architecture search. The CNN-LSTM has one seed on both
datasets; its ranking is suggestive only. MPS kernels are not bit-reproducible, so those rows can
differ in late digits between runs; everything on CPU is deterministic for a fixed thread count.

**FI-2010.** The distributed files are already normalised and sampled every ten messages, concatenate
stocks, and use smoothed labels known to flatter accuracy. Segments are cut at 3% mid jumps, a heuristic.
`z`-scoring uses the training part only.

**Execution.** No hidden liquidity, no reaction, no fees by tier (BX paid takers in 2019; $0.0030 is the
access fee cap and is conservative; a zero-fee variant is in the sweep). Queue positions ignore
hidden and odd-lot priority rules.

**Market making.** Quotes join a single venue without hedging. The simulated model's results do not
transfer and are shown separately.

**Portfolio section.** Ten-second returns of highly correlated funds; the covariance comparison on real
data is illustrative (two intervals overlap freely), the synthetic one is where the truth is known.

**LOBSTER.** The loader is tested on handwritten files in the documented format, not on real samples.
