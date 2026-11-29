#include "alphaforge/features.hpp"

namespace af {

namespace {
constexpr double kTick = 100.0;  // one cent in 1e-4 dollars
double ratio(double a, double b) { return b != 0.0 ? a / b : 0.0; }
}  // namespace

void IncrementBuilder::next(const EventColumns& c, std::size_t i, Increments& out) noexcept {
    out.fill(0);
    const std::int32_t* bp = c.bid_px + i * kDepth;
    const std::int32_t* ap = c.ask_px + i * kDepth;
    const std::int64_t* bs = c.bid_sz + i * kDepth;
    const std::int64_t* as = c.ask_sz + i * kDepth;

    prev_ts_ = ts_;
    ts_ = c.ts[i];
    if (prev_ts_ >= 0) {
        for (std::size_t m = 0; m < 5; ++m) {
            out[kOfi1 + m] = level_ofi(bp_[m], bs_[m], bp[m], bs[m], ap_[m], as_[m], ap[m], as[m]);
        }
    }
    for (std::size_t m = 0; m < 5; ++m) {
        bp_[m] = bp[m];
        bs_[m] = bs[m];
        ap_[m] = ap[m];
        as_[m] = as[m];
    }

    const std::int64_t side = c.side[i];
    const std::int64_t size = c.size[i];
    switch (static_cast<char>(c.type[i])) {
        case 'A':
            out[kAddVol] = size;
            break;
        case 'X':
        case 'D':
            out[kCancelVol] = size;
            out[kCancelSkew] = side * size;
            break;
        case 'U':
            out[kAddVol] = size;
            out[kCancelVol] = c.old_size[i];
            out[kCancelSkew] = side * c.old_size[i];
            break;
        case 'E':
        case 'C':
            // A resting bid that trades was hit by a seller.
            out[kSignedVol] = -side * size;
            out[kTradeVol] = size;
            break;
        case 'P':
            // ITCH always reports hidden prints as 'B', so they carry no direction.
            out[kTradeVol] = size;
            break;
        default:
            break;
    }

    if (bp[0] > 0 && ap[0] > 0) {
        const std::int64_t mid2 = std::int64_t{bp[0]} + ap[0];
        if (mid2_ != 0) {
            const std::int64_t d = mid2 - mid2_;
            out[kDMid] = d;
            out[kDMid2] = d * d;
            out[kDMidOfi] = d * out[kOfi1];
        }
        mid2_ = mid2;
        out[kDepth1] = bs[0] + as[0];
    }
    out[kOfiSq] = out[kOfi1] * out[kOfi1];
    out[kCount] = 1;
}

// ---- windows ------------------------------------------------------------------------------

PrefixWindows::PrefixWindows(std::size_t capacity)
    : rows_(capacity), ts_(capacity), mask_(capacity - 1) {}

void PrefixWindows::grow() {
    const std::size_t cap = rows_.size() * 2;
    std::vector<Row> rows(cap);
    std::vector<std::int64_t> ts(cap);
    const std::uint64_t oldest = head_ > mask_ ? head_ - mask_ - 1 : 0;
    for (std::uint64_t k = oldest; k < head_; ++k) {
        rows[k & (cap - 1)] = rows_[k & mask_];
        ts[k & (cap - 1)] = ts_[k & mask_];
    }
    rows_.swap(rows);
    ts_.swap(ts);
    mask_ = cap - 1;
}

void PrefixWindows::push(std::int64_t ts, const Increments& inc) {
    // The widest clock window decides how much history must survive. Differencing needs the
    // totals just before the window, hence one slot more. Event windows are far shorter.
    std::uint64_t& wide = tail_[kClockWindows.size() - 1];
    while (wide < head_ && ts_[wide & mask_] <= ts - kClockWindows.back()) ++wide;
    const std::uint64_t need = head_ - std::min(wide, head_ - std::min<std::uint64_t>(
                                                                  head_, kEventWindows.back()));
    if (need + 2 > rows_.size()) grow();
    for (std::size_t j = 0; j < kIncs; ++j) {
        running_.total[j] += static_cast<std::uint64_t>(inc[j]);
    }
    rows_[head_ & mask_] = running_;
    ts_[head_ & mask_] = ts;
    ++head_;
}

void PrefixWindows::sums(std::size_t w, Increments& out) {
    if (head_ == 0) {
        out.fill(0);
        return;
    }
    std::uint64_t& tail = tail_[w];
    if (w < kClockWindows.size()) {
        // A window that has not been read for a while may point below the ring's oldest slot; the
        // widest window's tail is always retained and always at or before this one's.
        tail = std::max(tail, tail_[kClockWindows.size() - 1]);
        const std::int64_t from = ts_[(head_ - 1) & mask_] - kClockWindows[w];
        while (ts_[tail & mask_] <= from) ++tail;
    } else {
        const std::uint64_t len = kEventWindows[w - kClockWindows.size()];
        tail = head_ > len ? head_ - len : 0;
    }
    if (tail == 0) {
        for (std::size_t j = 0; j < kIncs; ++j) out[j] = static_cast<std::int64_t>(running_.total[j]);
        return;
    }
    const Row& before = rows_[(tail - 1) & mask_];
    for (std::size_t j = 0; j < kIncs; ++j) {
        out[j] = static_cast<std::int64_t>(running_.total[j] - before.total[j]);
    }
}

EagerWindows::EagerWindows(std::size_t capacity)
    : rows_(capacity), ts_(capacity), mask_(capacity - 1) {}

void EagerWindows::grow() {
    const std::size_t cap = rows_.size() * 2;
    std::vector<Increments> rows(cap);
    std::vector<std::int64_t> ts(cap);
    const std::uint64_t oldest = head_ > mask_ ? head_ - mask_ - 1 : 0;
    for (std::uint64_t k = oldest; k < head_; ++k) {
        rows[k & (cap - 1)] = rows_[k & mask_];
        ts[k & (cap - 1)] = ts_[k & mask_];
    }
    rows_.swap(rows);
    ts_.swap(ts);
    mask_ = cap - 1;
}

void EagerWindows::push(std::int64_t ts, const Increments& inc) {
    std::uint64_t oldest = head_;
    for (std::size_t w = 0; w < kWindows; ++w) oldest = std::min(oldest, tail_[w]);
    if (head_ - oldest + 1 > rows_.size()) grow();
    rows_[head_ & mask_] = inc;
    ts_[head_ & mask_] = ts;
    ++head_;
    for (std::size_t w = 0; w < kWindows; ++w) {
        Increments& s = sums_[w];
        for (std::size_t j = 0; j < kIncs; ++j) s[j] += inc[j];
        std::uint64_t& tail = tail_[w];
        const auto drop = [&] {
            const Increments& r = rows_[tail & mask_];
            for (std::size_t j = 0; j < kIncs; ++j) s[j] -= r[j];
            ++tail;
        };
        if (w < kClockWindows.size()) {
            while (ts_[tail & mask_] <= ts - kClockWindows[w]) drop();
        } else {
            while (head_ - tail > kEventWindows[w - kClockWindows.size()]) drop();
        }
    }
}

// ---- output -------------------------------------------------------------------------------

namespace {

constexpr std::array<const char*, kWindows> kSuffix{"100ms", "1s", "10s", "60s", "20ev", "200ev"};

struct Writer {
    double* p;
    void operator()(double v) { *p++ = v; }
};

void write_row(const EventColumns& c, std::size_t i, std::int64_t prev_ts, std::int64_t open_ts,
               const std::array<Increments, kWindows>& w, Writer out) {
    const std::int32_t* bp = c.bid_px + i * kDepth;
    const std::int32_t* ap = c.ask_px + i * kDepth;
    const std::int64_t* bs = c.bid_sz + i * kDepth;
    const std::int64_t* as = c.ask_sz + i * kDepth;

    const double b1 = static_cast<double>(bs[0]);
    const double a1 = static_cast<double>(as[0]);
    out((ap[0] - bp[0]) / kTick);
    std::int64_t b = 0;
    std::int64_t a = 0;
    std::int64_t b5 = 0;
    std::int64_t a5 = 0;
    for (int m = 0; m < kDepth; ++m) {
        b += bs[m];
        a += as[m];
        if (m == 4) {
            b5 = b;
            a5 = a;
        }
        if (m == 0 || m == 2 || m == 4 || m == 9) {
            out(ratio(static_cast<double>(b - a), static_cast<double>(b + a)));
        }
    }
    // Microprice minus mid: half the spread times the touch imbalance.
    out(ratio(b1 - a1, b1 + a1) * 0.5 * (ap[0] - bp[0]) / kTick);
    out(std::log1p(b1 + a1));
    out(std::log1p(static_cast<double>(b5 + a5)));
    out(prev_ts >= 0 ? std::log10(1.0 + static_cast<double>(c.ts[i] - prev_ts)) : 0.0);
    out(static_cast<double>(c.ts[i] - open_ts) / 6e10);

    for (std::size_t k = 0; k < kWindows; ++k) {
        const Increments& s = w[k];
        const auto f = [&](int j) { return static_cast<double>(s[static_cast<std::size_t>(j)]); };
        const double depth = ratio(f(kDepth1), f(kCount));  // mean touch depth in the window
        out(ratio(f(kOfi1), depth));
        out(ratio(f(kOfi1) + f(kOfi2) + f(kOfi3) + f(kOfi4) + f(kOfi5), 5.0 * depth));
        out(ratio(f(kSignedVol), depth));
        out(f(kDMid) / (2.0 * kTick));
        if (k >= kClockWindows.size()) continue;
        out(std::sqrt(f(kDMid2)) / (2.0 * kTick));
        out(std::log1p(f(kTradeVol)));
        out(std::log1p(f(kCount)));
        out(ratio(f(kCancelVol), f(kAddVol) + f(kCancelVol)));
        out(ratio(f(kCancelSkew), f(kCancelVol)));
        if (k >= 2) {
            // Least squares slope of mid changes on OFI, ticks per 100 shares.
            out(ratio(f(kDMidOfi), f(kOfiSq)) * 100.0 / (2.0 * kTick));
        }
        if (k == 1 || k == 2) {
            for (int m = kOfi2; m <= kOfi5; ++m) out(ratio(f(m), depth));
        }
    }
}

}  // namespace

std::vector<std::string> feature_names() {
    std::vector<std::string> n{"spread",     "qi1",        "qi3",     "qi5",  "qi10",
                               "micro_dev",  "log_depth1", "log_depth5", "log_dt", "minutes"};
    for (std::size_t k = 0; k < kWindows; ++k) {
        const std::string s = std::string("_") + kSuffix[k];
        for (const char* base : {"ofi1", "ofi5", "svol", "mom"}) n.push_back(base + s);
        if (k >= kClockWindows.size()) continue;
        for (const char* base : {"rvol", "tvol", "nev", "cancel_ratio", "cancel_skew"}) {
            n.push_back(base + s);
        }
        if (k >= 2) n.push_back("impact" + s);
        if (k == 1 || k == 2) {
            for (const char* base : {"ofi_l2", "ofi_l3", "ofi_l4", "ofi_l5"}) n.push_back(base + s);
        }
    }
    return n;
}

std::size_t feature_count() {
    static const std::size_t n = feature_names().size();
    return n;
}

template <class Windows>
void compute_features(const EventColumns& c, const std::int64_t* sample, std::size_t n_samples,
                      std::int64_t open_ts, double* out) {
    Windows windows;
    IncrementBuilder builder;
    Increments inc;
    std::array<Increments, kWindows> w;
    const std::size_t width = feature_count();
    std::size_t k = 0;
    for (std::size_t i = 0; i < c.n && k < n_samples; ++i) {
        builder.next(c, i, inc);
        windows.push(c.ts[i], inc);
        if (static_cast<std::size_t>(sample[k]) != i) continue;
        for (std::size_t j = 0; j < kWindows; ++j) windows.sums(j, w[j]);
        write_row(c, i, builder.prev_ts(), open_ts, w, Writer{out + k * width});
        ++k;
    }
}

template <class Windows>
void window_sums(const EventColumns& c, std::int64_t* out) {
    Windows windows;
    IncrementBuilder builder;
    Increments inc;
    Increments s;
    for (std::size_t i = 0; i < c.n; ++i) {
        builder.next(c, i, inc);
        windows.push(c.ts[i], inc);
        for (std::size_t j = 0; j < kWindows; ++j) {
            windows.sums(j, s);
            std::copy(s.begin(), s.end(), out + (i * kWindows + j) * kIncs);
        }
    }
}

template void compute_features<PrefixWindows>(const EventColumns&, const std::int64_t*, std::size_t,
                                              std::int64_t, double*);
template void compute_features<EagerWindows>(const EventColumns&, const std::int64_t*, std::size_t,
                                             std::int64_t, double*);
template void window_sums<PrefixWindows>(const EventColumns&, std::int64_t*);
template void window_sums<EagerWindows>(const EventColumns&, std::int64_t*);

}  // namespace af
