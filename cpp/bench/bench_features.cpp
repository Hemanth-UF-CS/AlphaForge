// Native micro-benchmarks on an AFMD file: per-event latency, layouts, allocations.
//   af_bench FILE.afmd LOCATE
// One JSON object per line. Timings are of batches of 64 events, because the Apple timer ticks every
// 41.7 ns, so percentiles are of batch means and understate single-event tails.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#include "alphaforge/features.hpp"

namespace {
std::size_t g_allocs = 0;
}
void* operator new(std::size_t n) {
    ++g_allocs;
    if (void* p = std::malloc(n)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t n, std::align_val_t a) {
    ++g_allocs;
    const auto al = static_cast<std::size_t>(a);
    if (void* p = std::aligned_alloc(al, (n + al - 1) / al * al)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {

using namespace af;
using Clock = std::chrono::steady_clock;

// Running totals stored one column per increment rather than one cache line per event.
class ColumnWindows {
  public:
    explicit ColumnWindows(std::size_t cap) : mask_(cap - 1), ts_(cap) {
        for (auto& c : cols_) c.resize(cap);
    }
    void push(std::int64_t ts, const Increments& inc) {
        for (std::size_t j = 0; j < kIncs; ++j) {
            running_[j] += static_cast<std::uint64_t>(inc[j]);
            cols_[j][head_ & mask_] = running_[j];
        }
        ts_[head_ & mask_] = ts;
        ++head_;
    }
    void sums(std::size_t w, Increments& out) {
        std::uint64_t& tail = tail_[w];
        if (w < kClockWindows.size()) {
            const std::int64_t from = ts_[(head_ - 1) & mask_] - kClockWindows[w];
            while (ts_[tail & mask_] <= from) ++tail;
        } else {
            const std::uint64_t len = kEventWindows[w - kClockWindows.size()];
            tail = head_ > len ? head_ - len : 0;
        }
        for (std::size_t j = 0; j < kIncs; ++j) {
            const std::uint64_t before = tail == 0 ? 0 : cols_[j][(tail - 1) & mask_];
            out[j] = static_cast<std::int64_t>(running_[j] - before);
        }
    }

  private:
    std::size_t mask_;
    std::vector<std::int64_t> ts_;
    std::array<std::vector<std::uint64_t>, kIncs> cols_;
    std::array<std::uint64_t, kIncs> running_{};
    std::array<std::uint64_t, kWindows> tail_{};
    std::uint64_t head_{0};
};

struct Data {
    std::vector<std::int64_t> ts, size, old_size, entry, seq, bs, as;
    std::vector<std::uint8_t> type;
    std::vector<std::int8_t> side;
    std::vector<std::int32_t> price, old_price, bp, ap;
    std::vector<std::uint32_t> flags;
    EventColumns view() const {
        EventColumns c;
        c.n = ts.size();
        c.ts = ts.data();
        c.type = type.data();
        c.side = side.data();
        c.price = price.data();
        c.size = size.data();
        c.old_price = old_price.data();
        c.old_size = old_size.data();
        c.flags = flags.data();
        c.entry_seq = entry.data();
        c.seq = seq.data();
        c.bid_px = bp.data();
        c.bid_sz = bs.data();
        c.ask_px = ap.data();
        c.ask_sz = as.data();
        return c;
    }
};

Data load(const char* path, int locate) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) {
        std::perror(path);
        std::exit(1);
    }
    FileHeader h;
    if (std::fread(&h, sizeof h, 1, f) != 1 || h.record_size != sizeof(EventRecord)) std::exit(1);
    std::fseek(f, static_cast<long>(sizeof(SymbolEntry) * h.symbol_count), SEEK_CUR);
    Data d;
    EventRecord r;
    while (std::fread(&r, sizeof r, 1, f) == 1) {
        if (r.locate != locate) continue;
        d.ts.push_back(static_cast<std::int64_t>(r.ts));
        d.type.push_back(static_cast<std::uint8_t>(r.type));
        d.side.push_back(r.side);
        d.price.push_back(r.price);
        d.size.push_back(r.size);
        d.old_price.push_back(r.old_price);
        d.old_size.push_back(r.old_size);
        d.flags.push_back(r.flags);
        d.entry.push_back(static_cast<std::int64_t>(r.entry_seq));
        d.seq.push_back(static_cast<std::int64_t>(r.seq));
        for (int m = 0; m < kDepth; ++m) {
            d.bp.push_back(r.bids[m].price);
            d.bs.push_back(r.bids[m].size);
            d.ap.push_back(r.asks[m].price);
            d.as.push_back(r.asks[m].size);
        }
    }
    std::fclose(f);
    return d;
}

template <class W>
void bench(const char* name, const EventColumns& c, std::size_t every, std::size_t capacity) {
    constexpr std::size_t kBatch = 64;
    std::vector<double> ns;
    ns.reserve(c.n / kBatch * 40);
    std::int64_t sink = 0;
    std::size_t allocs = 0;
    for (int rep = 0; rep < 40; ++rep) {
        W w(capacity);
        IncrementBuilder b;
        Increments inc;
        Increments s;
        std::size_t warm = 0;
        for (std::size_t i = 0; i + kBatch <= c.n; i += kBatch) {
            const auto t0 = Clock::now();
            for (std::size_t k = i; k < i + kBatch; ++k) {
                b.next(c, k, inc);
                w.push(c.ts[k], inc);
                if (k % every == 0) {
                    for (std::size_t j = 0; j < kWindows; ++j) {
                        w.sums(j, s);
                        sink += s[kOfi1] + s[kCount];
                    }
                }
            }
            const auto t1 = Clock::now();
            if (rep > 0) ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / kBatch);
            if (i == c.n / 2 / kBatch * kBatch) warm = g_allocs;
        }
        allocs = g_allocs - warm;
    }
    std::sort(ns.begin(), ns.end());
    const auto q = [&](double p) { return ns[static_cast<std::size_t>(p * static_cast<double>(ns.size() - 1))]; };
    double mean = 0;
    for (const double v : ns) mean += v;
    mean /= static_cast<double>(ns.size());
    std::printf(
        "{\"bench\":\"%s\",\"read_every\":%zu,\"events\":%zu,\"mean_ns\":%.2f,\"p50_ns\":%.2f,"
        "\"p99_ns\":%.2f,\"p999_ns\":%.2f,\"allocations_second_half\":%zu,\"sink\":%lld}\n",
        name, every, c.n, mean, q(0.5), q(0.99), q(0.999), allocs, static_cast<long long>(sink % 7));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: af_bench FILE.afmd LOCATE\n");
        return 2;
    }
    const Data d = load(argv[1], std::atoi(argv[2]));
    const EventColumns c = d.view();
    for (const std::size_t every : {1UL, 8UL, 64UL}) {
        bench<EagerWindows>("eager sums", c, every, 1U << 15);
        bench<PrefixWindows>("running totals, row per event", c, every, 1U << 15);
        bench<ColumnWindows>("running totals, column per field", c, every, 1U << 15);
    }
    return 0;
}
