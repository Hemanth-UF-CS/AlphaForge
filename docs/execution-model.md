# Execution model

One symbol, one venue, replay of recorded events. `cpp/src/backtest.cpp` and
`backtest/reference.py` implement this text independently and must agree exactly.

## Time

Decisions happen after given events. An order sent at `t` reaches the exchange at `t + L` and acts on
the last book at or before that instant; arrival at exactly an event's time acts after it. After a
marketable order the policy waits for the answer, `2L`, before deciding again. One marketable order,
and one change per quote side, can be in flight.

## Marketable orders

Immediate-or-cancel, limited to the touch price seen when deciding plus `slip_ticks` (0 in the
experiments). They take displayed size level by level and never see hidden size. Shares already taken
at a price are remembered and not available again until an add refreshes that price. Nothing else in
the recorded future reacts.

## Resting orders

Post-only: crossing on arrival means rejection. On arrival the queue ahead is the displayed size at
that price.

| model | executions at our price | cancellations at our price |
|---|---|---|
| pessimistic | consume the queue ahead first, whoever they hit | assumed behind us (queue capped by displayed size) |
| exact | orders that joined before us reduce the queue; a trade of a later order means we would have traded | known from the order's entry sequence |
| optimistic | fill us immediately | as exact |

An execution at a worse price, or an opposite order posted through our price, fills us. Fills are
limited to the size of the triggering event. Maker fills are marked against the book *after* that event,
so the "spread" a maker appears to pay includes the event's own impact.

## Accounting

Integers in 1e-4 dollars: cash, fees, marks (twice the mid, to stay integral). `final_equity` equals
cash once flat. The last position closes at the opposite touch (`close_at_touch`), or by walking the
displayed book. The first version of the experiments walked the book and sent unprotected market
orders; on BX that bought stub quotes 70 to 180 ticks away and a few fills decided every comparison.
That variant is kept in the assumption sweep.

## Decomposition

* shortfall: price against the mid at decision
* delay: what the mid did while the order travelled
* spread paid: shortfall minus delay
* value at arrival mid: net P&L plus fees plus spread, i.e. what the forecast earned before friction
* markout: signed mid move after the fill

## Risk

Position cap in lots, optional drawdown stop that flattens and halts. Unknown options are errors.

## What replay cannot know

Whether other participants would have reacted, whether the queue we joined would have formed the same
way, whether a larger size would have been filled. Orders here are 100 shares to keep that bounded, but
on a book with a median of 58 shares at the touch (AAPL) it is not negligible. No Sharpe ratio is
reported: two partial days do not support one.
