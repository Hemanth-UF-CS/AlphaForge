# Literature

What each paper claims, and what was done here. "Replication" means the same estimator on different
data; "inspired" means the idea with a different estimator; nothing here claims to be new.

| paper | claim | here |
|---|---|---|
| Cont, Kukanov, Stoikov (2014), *The Price Impact of Order Book Events* | over 10 s bars, mid changes are linear in OFI with a high R²; trade imbalance explains much less; slope inversely proportional to depth | **replication**, one venue, 82 minutes, HAC errors: `01_cont_ofi` |
| Gould, Bonart (2016), *Queue Imbalance as a One-Tick-Ahead Price Predictor* | logistic in queue imbalance predicts the next mid move, far better for large-tick stocks | **replication** of the protocol (one random time per inter-move interval, half/half split): `02_queue_imbalance` |
| Zhang, Zohren, Roberts (2019), *DeepLOB* | CNN-LSTM on raw books beats earlier models on FI-2010 | **partial replication**: same architecture and data variant, a fraction of the training budget, one seed: `06_fi2010`; plus a smaller variant on ITCH: `05_deep` |
| Kolm, Turiel, Westray (2023), *Deep Order Flow Imbalance* | stationary order flow inputs beat raw book states | **inspired**: GRU on per-event five-level flow against CNN-LSTM on the book, same rows: `05_deep` |
| Avellaneda, Stoikov (2008) | inventory-dependent quotes cut P&L variance at little cost in mean | **replication** in simulation, plus the exact solution: `12_market_making` |
| Guéant, Lehalle, Fernandez-Tapia (2013) | exact solution of the same problem with inventory bounds | implemented and checked against the HJB equation |
| Cont, Stoikov, Talreja (2010) | Poisson order book | **inspired**: generator of synthetic ITCH |
| Ntakaris et al. (2018), FI-2010 | benchmark dataset | used |
| Seitzer et al. (2022), β-NLL | repairs mean learning in heteroscedastic networks | used as the training loss |
| Lakshminarayanan et al. (2017), deep ensembles | disagreement as epistemic uncertainty | used |
| Ledoit, Wolf (2003, 2004) | shrinkage | implemented, checked against scikit-learn |
| Rockafellar, Uryasev (2000) | CVaR by linear programming | implemented |
| Romano, Wolf (2005) | step-down max-T | implemented |
| López de Prado (2018) | purging and embargo | implemented |
| Zhang, Mykland, Aït-Sahalia (2005) | two-scale realised variance | implemented |

## The combination studied here

An ensemble that conditions mean and variance on the trader's latency, feeding a policy that charges
cost, shrinks by epistemic uncertainty and penalises inventory. Every ingredient is known. The
question is which ones matter once measured together, and the answer is in `RESEARCH_REPORT.md`.
