# Questions to be ready for

Short answers; the derivations are in `mathematical-foundations.md`, the numbers in `results/`.

**What did you find, in one sentence?** Order book state predicts sub-second mid moves on BX strongly and
significantly, most of that is gone by 100 ms, and what remains is worth under a third of the spread
needed to collect it.

**Why should I believe the IC?** Purged walk-forward, intervals over 60 s blocks with all symbols
together, noise and shifted-label controls, a second day evaluated once. And the sign test: a random
score on noise rejects at 5%.

**Your shifted-label control is "significant" 29% of the time. Bug?** It was the first thing I checked. A
model fit to wrong labels is a random direction in feature space; random directions of informative
features correlate with the future. On noise features the rate is nominal.

**Why blocks of 60 s in runs of two?** The longest label is 60 s. Shorter blocks would cut dependence;
longer ones would leave too few.

**Why do trees beat the CNN?** Sample size, signal-to-noise, and inputs: the features already encode the
stationarity the network would have to learn. The order-flow GRU, with stationary inputs, nearly
catches up and wins at 10 s, in line with Kolm et al.

**Why does the latency-conditioned net lose to refitting trees per latency?** Conditioning mostly fixes
scale, and six separate tree models can do that too. Its benefit is one model for a continuum of
latencies plus a variance; the data did not reward it with accuracy.

**What does conditioning buy at all?** Not ranking: a zero-latency model keeps its IC. It buys magnitude.
At 1 s latency the zero-latency model's forecasts are far too large (negative R²), and policies that
compare the forecast with a cost need the magnitude.

**Is β-NLL a proper score?** No, and that bit me: early stopping on it picked underfit variances. Train on it,
select on NLL.

**Policy 3 loses least. Is it better?** It trades less. Zero trades beat all three. The right claims are
conditional: given trading, which terms reduce the cost of trading.

**Why charge the round trip on entry and nothing on exit?** The exit cost is certain once you enter. Charging
it on exit creates positions that are never worth closing.

**What does queue position need that aggregated depth lacks?** Whether a cancel was ahead of you. ITCH gives
order ids; the AFMD record carries the entry sequence of the touched order, so "ahead" is a comparison.

**Where does replay lie to you?** Reaction. Everything after your order would have been different. Also
selection: you are filled exactly when someone wanted to trade against you; see the markouts.

**Derive the AS spread.** HJB, ansatz, first-order condition; then why the quadratic expansion overstates
the skew for large `q` and `τ`, and the linear ODE that replaces it.

**Why is sample covariance bad for minimum variance?** It inverts; small eigenvalues are the noisiest and
get the largest weights. At p/n = 0.8 the portfolio is twice as risky as optimal while claiming a
fifth of its realised risk.

**VaR or CVaR?** CVaR is coherent and has a convex program; the test builds the two-bond counterexample.

**Why integers in the feature engine?** So equality is a test. Four implementations agree bit for bit on
window sums, and only ratios are floating point.

**Why running totals rather than updating each window?** Reading is rare and writing is constant. Cost per
event is one 16-word add; a window costs two lookups when read. Differences of wrapped totals are
exact in modular arithmetic.

**What would you do with more data?** Primary venue plus BX, synchronised: regress BX moves on Nasdaq's
book to split lead-lag from prediction. Then many days, to get blocks that are days.

**What would change your mind about profitability?** Maker economics with a hedge, NBBO spreads of one tick,
and queue value. Not a bigger network.

## Things to be able to modify live

* add a feature: `Inc` enum or `write_row`, the NumPy twin, and the tests say if they differ
* add a policy term: `decide_target` in both engines; Hypothesis finds disagreements
* change the bootstrap unit: `block_ids`
* add a latency: `LATENCIES_NS`, labels and purging follow
