#include "alphaforge/backtest.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace af {
namespace {

constexpr std::int64_t kNever = std::numeric_limits<std::int64_t>::max();

struct Taker {
    std::int64_t arrive{kNever};
    std::int32_t qty{0};  // signed
    std::int32_t limit{0};
    std::int64_t decision{-1};
    std::int64_t decision_mid2{0};
};

struct Resting {
    bool live{false};
    std::int32_t price{0};
    std::int32_t rem{0};
    std::int64_t ahead{0};
    std::int64_t entry{0};  // every order that joined after this seq is behind us
    std::int64_t decision{-1};
    std::int64_t decision_mid2{0};
};

// A quote change in flight. price 0 means cancel only.
struct QuoteAction {
    std::int64_t arrive{kNever};
    std::int32_t price{0};
    std::int64_t decision{-1};
    std::int64_t decision_mid2{0};
};

struct Consumed {
    std::int32_t price;
    std::int64_t qty;
};

class Engine {
  public:
    Engine(const EventColumns& c, const std::int64_t* idx, const double* mu, const double* sigma,
           const double* unc, std::size_t n, const BacktestConfig& cfg)
        : c_(c), idx_(idx), mu_(mu), sigma_(sigma), unc_(unc), n_(n), cfg_(cfg) {
        res_.equity2.reserve(n);
        res_.position.reserve(n);
    }

    BacktestResult run() {
        std::size_t k = 0;
        for (std::size_t i = 0; i < c_.n && k < n_; ++i) {
            arrivals(c_.ts[i]);
            cur_ = static_cast<std::int64_t>(i);
            on_event(i);
            while (k < n_ && idx_[k] == cur_) {
                if (!dead_) decide(k);
                record();
                ++k;
            }
        }
        // Whatever is still in flight after the last decision is abandoned and the position is
        // closed against the book as it stands there.
        liquidate();
        res_.cash = cash_;
        res_.final_equity = cash_;
        if (res_.unliquidated != 0) res_.final_equity = (2 * cash_ + pos_ * mid2_) / 2;
        return std::move(res_);
    }

  private:
    const std::int32_t* bp() const { return c_.bid_px + cur_ * kDepth; }
    const std::int32_t* ap() const { return c_.ask_px + cur_ * kDepth; }
    const std::int64_t* bs() const { return c_.bid_sz + cur_ * kDepth; }
    const std::int64_t* as() const { return c_.ask_sz + cur_ * kDepth; }

    void arrivals(std::int64_t now) {
        // Orders that reach the exchange strictly before the next event act on the current book.
        if (cur_ < 0) return;
        if (taker_.arrive < now) {
            const Taker t = taker_;
            taker_ = Taker{};
            sweep(t.qty, t.limit, t.arrive, t.decision, t.decision_mid2, true);
        }
        for (int s : {0, 1}) {
            if (action_[s].arrive < now) apply_quote(s);
        }
    }

    void fill(std::int64_t ts, std::int32_t qty, std::int32_t price, bool maker,
              std::int64_t decision, std::int64_t decision_mid2) {
        const std::int32_t per = maker ? cfg_.fee_make : cfg_.fee_take;
        const std::int32_t fee = per * std::abs(qty);
        cash_ -= std::int64_t{qty} * price + fee;
        res_.fees += fee;
        pos_ += qty;
        res_.filled += std::abs(qty);
        res_.fills.push_back(
            {ts, cur_, decision, mid2_, decision_mid2, price, qty, maker ? 1 : 0, fee});
    }

    std::int64_t consumed(int side, std::int32_t price) const {
        for (const Consumed& x : eaten_[side]) {
            if (x.price == price) return x.qty;
        }
        return 0;
    }
    void consume(int side, std::int32_t price, std::int64_t qty) {
        for (Consumed& x : eaten_[side]) {
            if (x.price == price) {
                x.qty += qty;
                return;
            }
        }
        eaten_[side].push_back({price, qty});
    }

    void sweep(std::int32_t qty, std::int32_t limit, std::int64_t ts, std::int64_t decision,
               std::int64_t decision_mid2, bool count) {
        const bool buy = qty > 0;
        const int side = buy ? 1 : 0;  // the side being taken
        std::int64_t left = std::abs(qty);
        if (count) res_.requested += left;
        const std::int32_t* px = buy ? ap() : bp();
        const std::int64_t* sz = buy ? as() : bs();
        for (int m = 0; m < kDepth && left > 0 && px[m] > 0; ++m) {
            if (limit > 0 && (buy ? px[m] > limit : px[m] < limit)) break;
            const std::int64_t avail = sz[m] - consumed(side, px[m]);
            if (avail <= 0) continue;
            const std::int64_t take = std::min(avail, left);
            consume(side, px[m], take);
            left -= take;
            fill(ts, static_cast<std::int32_t>(buy ? take : -take), px[m], false, decision,
                 decision_mid2);
        }
    }

    void apply_quote(int s) {
        const QuoteAction a = action_[s];
        action_[s] = QuoteAction{};
        rest_[s] = Resting{};
        if (a.price == 0) return;
        const bool bid = s == 0;
        const std::int32_t opp = bid ? ap()[0] : bp()[0];
        if (opp > 0 && (bid ? a.price >= opp : a.price <= opp)) {
            ++res_.rejected;
            return;
        }
        Resting r;
        r.live = true;
        r.price = a.price;
        r.rem = cfg_.lot;
        r.entry = c_.seq[cur_];
        r.decision = a.decision;
        r.decision_mid2 = a.decision_mid2;
        r.ahead = displayed(s, a.price);
        rest_[s] = r;
        ++res_.orders;
        res_.requested += cfg_.lot;
    }

    std::int64_t displayed(int s, std::int32_t price) const {
        const std::int32_t* px = s == 0 ? bp() : ap();
        const std::int64_t* sz = s == 0 ? bs() : as();
        for (int m = 0; m < kDepth; ++m) {
            if (px[m] == price) return sz[m];
        }
        return 0;
    }

    void rest_fill(int s, std::int64_t qty) {
        Resting& r = rest_[s];
        const auto q = static_cast<std::int32_t>(std::min<std::int64_t>(r.rem, qty));
        if (q <= 0) return;
        fill(c_.ts[cur_], s == 0 ? q : -q, r.price, true, r.decision, r.decision_mid2);
        r.rem -= q;
        if (r.rem == 0) r.live = false;
    }

    void on_event(std::size_t i) {
        if (bp()[0] > 0 && ap()[0] > 0) mid2_ = std::int64_t{bp()[0]} + ap()[0];
        const char type = static_cast<char>(c_.type[i]);
        const std::int8_t side = c_.side[i];
        if (type == 'A' || type == 'U') {
            auto& e = eaten_[side > 0 ? 0 : 1];
            std::erase_if(e, [&](const Consumed& x) { return x.price == c_.price[i]; });
        }
        if (cfg_.policy != Policy::Quote) return;
        for (int s : {0, 1}) {
            Resting& r = rest_[s];
            if (!r.live) continue;
            const bool bid = s == 0;
            const std::int8_t mine = bid ? 1 : -1;
            if (type == 'E' || type == 'C') {
                if (side != mine) continue;
                const std::int32_t rp = type == 'C' ? c_.old_price[i] : c_.price[i];
                if (bid ? rp < r.price : rp > r.price) {
                    rest_fill(s, c_.size[i]);  // someone with worse price traded
                } else if (rp == r.price) {
                    trade_at(s, c_.size[i], c_.entry_seq[i]);
                }
            } else if (type == 'X' || type == 'D') {
                if (side == mine && c_.price[i] == r.price) {
                    cancel_at(s, c_.size[i], c_.entry_seq[i]);
                }
            } else if (type == 'U') {
                if (side == mine && c_.old_price[i] == r.price) {
                    cancel_at(s, c_.old_size[i], c_.entry_seq[i]);
                }
                crossing(s, side, c_.price[i], c_.size[i]);
            } else if (type == 'A') {
                crossing(s, side, c_.price[i], c_.size[i]);
            }
            if (r.live && cfg_.queue == QueueModel::Pessimistic) {
                r.ahead = std::min(r.ahead, displayed(s, r.price));
            }
        }
    }

    void trade_at(int s, std::int64_t size, std::int64_t entry) {
        Resting& r = rest_[s];
        switch (cfg_.queue) {
            case QueueModel::Optimistic:
                rest_fill(s, size);
                break;
            case QueueModel::Exact:
                if (entry <= r.entry) {
                    r.ahead = std::max<std::int64_t>(0, r.ahead - size);
                } else {
                    rest_fill(s, size);
                }
                break;
            case QueueModel::Pessimistic: {
                const std::int64_t used = std::min(r.ahead, size);
                r.ahead -= used;
                rest_fill(s, size - used);
                break;
            }
        }
    }

    void cancel_at(int s, std::int64_t size, std::int64_t entry) {
        Resting& r = rest_[s];
        if (cfg_.queue != QueueModel::Pessimistic && entry <= r.entry) {
            r.ahead = std::max<std::int64_t>(0, r.ahead - size);
        }
    }

    // An opposite order posted at or through our price would have traded with us.
    void crossing(int s, std::int8_t side, std::int32_t price, std::int64_t size) {
        const Resting& r = rest_[s];
        if (!r.live) return;
        if (s == 0 ? (side < 0 && price <= r.price) : (side > 0 && price >= r.price)) {
            rest_fill(s, size);
        }
    }

    void decide(std::size_t k) {
        if (mid2_ == 0 || bp()[0] == 0 || ap()[0] == 0) return;
        const std::int64_t equity2 = 2 * cash_ + pos_ * mid2_;
        peak2_ = std::max(peak2_, equity2);
        if (cfg_.max_drawdown > 0 && peak2_ - equity2 > 2 * cfg_.max_drawdown) {
            dead_ = true;
            res_.killed = 1;
            rest_[0] = rest_[1] = Resting{};
            action_[0] = action_[1] = QuoteAction{};
            taker_ = Taker{};
            liquidate();
            return;
        }
        if (cfg_.policy == Policy::Target) {
            decide_target(k);
        } else {
            decide_quote(k);
        }
    }

    void decide_target(std::size_t k) {
        const std::int64_t now = c_.ts[cur_];
        if (taker_.arrive != kNever || now < busy_until_) return;
        const double raw = mu_[k];
        const double mag = std::max(0.0, std::abs(raw) - cfg_.unc_mult * unc_[k]);
        if (!(mag > cfg_.threshold)) {
            if (cfg_.risk_aversion == 0.0 || pos_ == 0) return;
        }
        const double mu = mag > cfg_.threshold ? std::copysign(mag, raw) : 0.0;
        const double half = 0.5 * (ap()[0] - bp()[0]) / cfg_.tick;
        const double fee = static_cast<double>(cfg_.fee_take) / cfg_.tick;
        const double open_cost = std::max(0.0, cfg_.cost_mult * 2.0 * (half + fee));
        const double var = sigma_[k] * sigma_[k];
        const auto held = static_cast<std::int32_t>(pos_ / cfg_.lot);
        double best = -std::numeric_limits<double>::infinity();
        std::int32_t target = held;
        // Ties keep the smaller move, so equal utilities never cause trading.
        for (std::int32_t d = 0; d <= 2 * cfg_.max_lots + std::abs(held); ++d) {
            for (const std::int32_t q : {held + d, held - d}) {
                if (std::abs(q) > cfg_.max_lots) continue;
                const bool same = (q >= 0) == (held >= 0);
                const std::int32_t opened =
                    same ? std::max(0, std::abs(q) - std::abs(held)) : std::abs(q);
                const double u = q * mu - opened * open_cost -
                                 cfg_.risk_aversion * var * static_cast<double>(q) * q;
                if (u > best) {
                    best = u;
                    target = q;
                }
            }
        }
        const std::int32_t qty = target * cfg_.lot - static_cast<std::int32_t>(pos_);
        if (qty == 0) return;
        ++res_.orders;
        taker_.arrive = now + cfg_.latency_ns;
        taker_.qty = qty;
        taker_.decision = static_cast<std::int64_t>(k);
        taker_.decision_mid2 = mid2_;
        taker_.limit = 0;
        if (cfg_.slip_ticks >= 0) {
            taker_.limit = qty > 0 ? ap()[0] + cfg_.slip_ticks * cfg_.tick
                                   : std::max(1, bp()[0] - cfg_.slip_ticks * cfg_.tick);
        }
        busy_until_ = now + 2 * cfg_.latency_ns;
    }

    void decide_quote(std::size_t k) {
        const double lots = static_cast<double>(pos_) / cfg_.lot;
        const double mid = 0.5 * static_cast<double>(mid2_) / cfg_.tick;
        const double r = mid + cfg_.alpha_weight * mu_[k] - cfg_.skew * sigma_[k] * sigma_[k] * lots;
        auto bid = static_cast<std::int32_t>(std::floor(r - cfg_.half_spread)) * cfg_.tick;
        auto ask = static_cast<std::int32_t>(std::ceil(r + cfg_.half_spread)) * cfg_.tick;
        bid = std::min(bid, ap()[0] - cfg_.tick);
        ask = std::max(ask, bp()[0] + cfg_.tick);
        if (pos_ >= std::int64_t{cfg_.max_lots} * cfg_.lot) bid = 0;
        if (pos_ <= -std::int64_t{cfg_.max_lots} * cfg_.lot) ask = 0;
        set_quote(0, std::max(bid, 0), k);
        set_quote(1, ask, k);
    }

    void set_quote(int s, std::int32_t price, std::size_t k) {
        if (action_[s].arrive != kNever) return;  // one change per side in flight
        const std::int32_t have = rest_[s].live ? rest_[s].price : 0;
        if (have == price) return;
        action_[s] = {c_.ts[cur_] + cfg_.latency_ns, price, static_cast<std::int64_t>(k), mid2_};
    }

    void record() {
        res_.equity2.push_back(2 * cash_ + pos_ * mid2_);
        res_.position.push_back(static_cast<std::int32_t>(pos_));
    }

    void liquidate() {
        if (pos_ == 0 || cur_ < 0) return;
        // Forced, so it ignores latency and price protection and may go through the whole ladder.
        const std::int32_t opp = pos_ > 0 ? bp()[0] : ap()[0];
        if (cfg_.close_at_touch != 0 && opp > 0) {
            fill(c_.ts[cur_], static_cast<std::int32_t>(-pos_), opp, false, -1, mid2_);
            res_.unliquidated = pos_;
            return;
        }
        sweep(static_cast<std::int32_t>(-pos_), 0, c_.ts[cur_], -1, mid2_, false);
        res_.unliquidated = pos_;
    }

    const EventColumns& c_;
    const std::int64_t* idx_;
    const double* mu_;
    const double* sigma_;
    const double* unc_;
    std::size_t n_;
    BacktestConfig cfg_;

    std::int64_t cur_{-1};
    std::int64_t mid2_{0};
    std::int64_t cash_{0};
    std::int64_t pos_{0};
    std::int64_t peak2_{0};
    std::int64_t busy_until_{std::numeric_limits<std::int64_t>::min()};
    bool dead_{false};
    Taker taker_;
    Resting rest_[2];
    QuoteAction action_[2];
    std::vector<Consumed> eaten_[2];
    BacktestResult res_;
};

}  // namespace

BacktestResult run_backtest(const EventColumns& c, const std::int64_t* idx, const double* mu,
                            const double* sigma, const double* unc, std::size_t n,
                            const BacktestConfig& cfg) {
    if (cfg.lot <= 0 || cfg.max_lots < 0 || cfg.tick <= 0 || cfg.latency_ns < 0) {
        throw std::invalid_argument("invalid backtest configuration");
    }
    for (std::size_t k = 0; k < n; ++k) {
        if (idx[k] < 0 || static_cast<std::size_t>(idx[k]) >= c.n || (k > 0 && idx[k] <= idx[k - 1])) {
            throw std::invalid_argument("decision indices must be increasing and in range");
        }
    }
    return Engine(c, idx, mu, sigma, unc, n, cfg).run();
}

}  // namespace af
