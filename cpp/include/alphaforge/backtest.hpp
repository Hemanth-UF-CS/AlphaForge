// Deterministic replay backtester for one symbol. Cash, prices and fees are integers in 1e-4
// dollars, so accounting identities hold exactly. docs/execution-model.md states every rule.
#pragma once

#include <cstdint>
#include <vector>

#include "alphaforge/features.hpp"

namespace af {

enum class Policy : std::int32_t { Target = 0, Quote = 1 };
// How a resting order's place in the queue moves.
enum class QueueModel : std::int32_t {
    Pessimistic = 0,  // cancellations are assumed to come from behind
    Exact = 1,        // order-by-order priority from the feed
    Optimistic = 2    // any trade at the price fills first
};

struct BacktestConfig {
    std::int64_t latency_ns{0};       // decision to exchange, and back again
    std::int32_t tick{100};
    std::int32_t fee_take{0};         // per share, 1e-4 dollars, negative is a rebate
    std::int32_t fee_make{0};
    std::int32_t lot{100};
    std::int32_t max_lots{1};
    Policy policy{Policy::Target};
    QueueModel queue{QueueModel::Exact};
    double threshold{0.0};     // ticks; Target does nothing when |mu| is not above this
    double cost_mult{0.0};     // multiple of the round-trip cost charged on opening lots
    double unc_mult{0.0};      // |mu| is shrunk by this many units of `unc`
    double risk_aversion{0.0};  // per lot^2 per tick^2
    std::int32_t slip_ticks{-1};  // price protection on marketable orders, -1 for none
    double half_spread{1.0};   // Quote: ticks either side of the reservation price
    double skew{0.0};          // Quote: ticks of reservation price per lot of inventory, times sigma^2
    double alpha_weight{0.0};  // Quote: how much of mu moves the reservation price
    // Closing trades (end of data, drawdown stop): 0 walks the displayed book, 1 trades any size at
    // the touch. A thin book's far levels are stub quotes that nobody would liquidate into.
    std::int32_t close_at_touch{0};
    std::int64_t max_drawdown{0};  // 1e-4 dollars, 0 for none; flattens and stops
};

struct FillRecord {
    std::int64_t ts;
    std::int64_t event;     // index of the last event processed before or at the fill
    std::int64_t decision;  // index into the decision arrays, -1 for liquidation
    std::int64_t mid2;      // bid+ask when filled
    std::int64_t decision_mid2;
    std::int32_t price;
    std::int32_t qty;       // signed, + buy
    std::int32_t maker;
    std::int32_t fee;       // total
};

struct BacktestResult {
    std::vector<FillRecord> fills;
    std::vector<std::int64_t> equity2;   // per decision, twice the marked equity
    std::vector<std::int32_t> position;  // per decision, shares
    std::int64_t cash{0};
    std::int64_t fees{0};
    std::int64_t final_equity{0};
    std::int64_t orders{0};
    std::int64_t requested{0};  // shares sent in marketable orders or rested
    std::int64_t filled{0};
    std::int64_t rejected{0};   // post-only orders that would have crossed
    std::int64_t killed{0};
    std::int64_t unliquidated{0};  // shares left when the closing book had no bid or ask
};

// Decisions are made after event decision_idx[k] (increasing). mu, sigma and unc are in ticks.
BacktestResult run_backtest(const EventColumns& c, const std::int64_t* decision_idx,
                            const double* mu, const double* sigma, const double* unc,
                            std::size_t n_decisions, const BacktestConfig& cfg);

}  // namespace af
