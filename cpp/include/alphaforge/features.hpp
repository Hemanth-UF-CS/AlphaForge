// Streaming microstructure features. Everything accumulated over a window is an integer (shares,
// price units, counts), so window sums are exact and independent of how they were computed. Only
// the final ratios are floating point.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "alphaforge/afmd.hpp"

namespace af {

// Column pointers for one symbol. Level arrays are row-major [n][kDepth].
struct EventColumns {
    std::size_t n{0};
    const std::int64_t* ts{nullptr};
    const std::uint8_t* type{nullptr};
    const std::int8_t* side{nullptr};
    const std::int32_t* price{nullptr};
    const std::int64_t* size{nullptr};
    const std::int32_t* old_price{nullptr};
    const std::int64_t* old_size{nullptr};
    const std::uint32_t* flags{nullptr};
    const std::int64_t* entry_seq{nullptr};
    const std::int64_t* seq{nullptr};
    const std::int32_t* bid_px{nullptr};
    const std::int64_t* bid_sz{nullptr};
    const std::int32_t* ask_px{nullptr};
    const std::int64_t* ask_sz{nullptr};
};

// What one event adds to every window. Sixteen words, one Apple cache line.
enum Inc : int {
    kOfi1,
    kOfi2,
    kOfi3,
    kOfi4,
    kOfi5,
    kSignedVol,   // aggressor-signed executed shares (+ buyer initiated)
    kTradeVol,    // executed shares, hidden prints included
    kAddVol,
    kCancelVol,
    kCancelSkew,  // cancelled bid shares minus cancelled ask shares
    kDMid,        // change of bid+ask, 1e-4 dollars
    kDMid2,
    kDMidOfi,
    kOfiSq,
    kDepth1,      // bid size + ask size at the touch
    kCount,
    kIncs
};
using Increments = std::array<std::int64_t, kIncs>;

// Per-level order flow contribution (Cont, Kukanov and Stoikov, eq. 1).
inline std::int64_t level_ofi(std::int32_t pb0, std::int64_t qb0, std::int32_t pb1,
                              std::int64_t qb1, std::int32_t pa0, std::int64_t qa0,
                              std::int32_t pa1, std::int64_t qa1) noexcept {
    // An absent ask is infinitely high, an absent bid (price 0) is already infinitely low.
    const std::int32_t inf = std::numeric_limits<std::int32_t>::max();
    pa0 = pa0 == 0 ? inf : pa0;
    pa1 = pa1 == 0 ? inf : pa1;
    std::int64_t e = 0;
    if (pb1 >= pb0) e += qb1;
    if (pb1 <= pb0) e -= qb0;
    if (pa1 <= pa0) e -= qa1;
    if (pa1 >= pa0) e += qa0;
    return e;
}

// Turns consecutive book states into increments. Shared by every window strategy.
class IncrementBuilder {
  public:
    void next(const EventColumns& c, std::size_t i, Increments& out) noexcept;
    [[nodiscard]] std::int64_t prev_ts() const noexcept { return prev_ts_; }

  private:
    std::array<std::int32_t, 5> bp_{}, ap_{};
    std::array<std::int64_t, 5> bs_{}, as_{};
    std::int64_t mid2_{0};
    std::int64_t prev_ts_{-1};
    std::int64_t ts_{-1};
};

inline constexpr std::array<std::int64_t, 4> kClockWindows{100'000'000, 1'000'000'000,
                                                           10'000'000'000, 60'000'000'000};
inline constexpr std::array<std::size_t, 2> kEventWindows{20, 200};
inline constexpr std::size_t kWindows = kClockWindows.size() + kEventWindows.size();

// Window sums by differencing a ring of running totals. Work per event is one 16-word add; a
// window costs something only when it is read. Totals may wrap, differences stay exact.
class PrefixWindows {
  public:
    explicit PrefixWindows(std::size_t capacity = 1U << 12);
    void push(std::int64_t ts, const Increments& inc);
    void sums(std::size_t window, Increments& out);

  private:
    struct alignas(128) Row {
        std::array<std::uint64_t, kIncs> total{};
    };
    void grow();

    std::vector<Row> rows_;  // rows_[k & mask] = totals after event k
    std::vector<std::int64_t> ts_;
    std::size_t mask_;
    std::uint64_t head_{0};  // events pushed
    std::array<std::uint64_t, kWindows> tail_{};  // first event inside the window
    Row running_{};
};

// The textbook alternative: keep every window's sum up to date on every event.
class EagerWindows {
  public:
    explicit EagerWindows(std::size_t capacity = 1U << 12);
    void push(std::int64_t ts, const Increments& inc);
    void sums(std::size_t window, Increments& out) const { out = sums_[window]; }

  private:
    void grow();
    std::vector<Increments> rows_;
    std::vector<std::int64_t> ts_;
    std::size_t mask_;
    std::uint64_t head_{0};
    std::array<std::uint64_t, kWindows> tail_{};
    std::array<Increments, kWindows> sums_{};
};

std::vector<std::string> feature_names();
std::size_t feature_count();

// `sample` holds increasing event indices; row k of `out` uses events 0..sample[k] only.
template <class Windows>
void compute_features(const EventColumns& c, const std::int64_t* sample, std::size_t n_samples,
                      std::int64_t open_ts, double* out);

extern template void compute_features<PrefixWindows>(const EventColumns&, const std::int64_t*,
                                                     std::size_t, std::int64_t, double*);
extern template void compute_features<EagerWindows>(const EventColumns&, const std::int64_t*,
                                                    std::size_t, std::int64_t, double*);

// Raw window sums for differential tests: out is [n][kWindows][kIncs].
template <class Windows>
void window_sums(const EventColumns& c, std::int64_t* out);
extern template void window_sums<PrefixWindows>(const EventColumns&, std::int64_t*);
extern template void window_sums<EagerWindows>(const EventColumns&, std::int64_t*);

}  // namespace af
