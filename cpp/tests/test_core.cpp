// Native checks meant to run under sanitizers: arbitrary bytes into the reader, arbitrary books
// through both window strategies and the replay engine.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "alphaforge/backtest.hpp"
#include "alphaforge/features.hpp"
#include "alphaforge/itch_reader.hpp"

using namespace af;

#define CHECK(x)                                                     \
    do {                                                             \
        if (!(x)) {                                                  \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            std::exit(1);                                            \
        }                                                            \
    } while (0)

namespace {

struct Book {
    std::vector<std::int64_t> ts, size, old_size, entry, seq, bs, as;
    std::vector<std::uint8_t> type;
    std::vector<std::int8_t> side;
    std::vector<std::int32_t> price, old_price, bp, ap;
    std::vector<std::uint32_t> flags;

    Book(std::size_t n, unsigned seed) {
        std::mt19937_64 g(seed);
        const auto u = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(g); };
        const char types[] = "AXDECUPQH";
        std::int64_t t = 1'000'000'000;
        for (std::size_t i = 0; i < n; ++i) {
            t += u(0, 3) == 0 ? 0 : std::int64_t{u(1, 2000)} * u(1, 100'000);
            ts.push_back(t);
            type.push_back(static_cast<std::uint8_t>(types[u(0, 8)]));
            side.push_back(u(0, 1) ? 1 : -1);
            price.push_back(100 * u(990, 1010));
            old_price.push_back(100 * u(990, 1010));
            size.push_back(u(1, 3000));
            old_size.push_back(u(1, 3000));
            flags.push_back(1);
            seq.push_back(static_cast<std::int64_t>(3 * i + 1));
            entry.push_back(u(0, static_cast<int>(3 * i + 1)));
            const int nb = u(0, kDepth);
            const int na = u(0, kDepth);
            for (int m = 0; m < kDepth; ++m) {
                bp.push_back(m < nb ? 100 * (1000 - m) : 0);
                bs.push_back(m < nb ? u(1, 900) : 0);
                ap.push_back(m < na ? 100 * (1002 + m) : 0);
                as.push_back(m < na ? u(1, 900) : 0);
            }
        }
    }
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

void windows() {
    for (unsigned seed = 0; seed < 20; ++seed) {
        const Book b(1500, seed);
        const EventColumns c = b.view();
        std::vector<std::int64_t> x(c.n * kWindows * kIncs), y(x.size());
        window_sums<PrefixWindows>(c, x.data());
        window_sums<EagerWindows>(c, y.data());
        CHECK(x == y);
    }
    // Enough events inside the widest window to make the rings grow several times.
    Book b(40'000, 99);
    for (std::size_t i = 0; i < b.ts.size(); ++i) b.ts[i] = static_cast<std::int64_t>(i) * 1000;
    const EventColumns c = b.view();
    PrefixWindows p(16);
    EagerWindows e(16);
    IncrementBuilder k1, k2;
    Increments a, s, t;
    for (std::size_t i = 0; i < c.n; ++i) {
        k1.next(c, i, a);
        p.push(c.ts[i], a);
        k2.next(c, i, a);
        e.push(c.ts[i], a);
        if (i % 997 != 0) continue;
        for (std::size_t w = 0; w < kWindows; ++w) {
            p.sums(w, s);
            e.sums(w, t);
            CHECK(s == t);
        }
    }
}

void features() {
    const Book b(800, 5);
    const EventColumns c = b.view();
    std::vector<std::int64_t> rows;
    for (std::int64_t i = 0; i < 800; i += 7) rows.push_back(i);
    std::vector<double> out(rows.size() * feature_count());
    compute_features<PrefixWindows>(c, rows.data(), rows.size(), 0, out.data());
    for (const double v : out) CHECK(std::isfinite(v));
    CHECK(feature_names().size() == feature_count());
}

void replay() {
    std::mt19937_64 g(7);
    for (unsigned seed = 0; seed < 200; ++seed) {
        const Book b(300, 1000 + seed);
        const EventColumns c = b.view();
        std::vector<std::int64_t> idx;
        std::vector<double> mu, one;
        for (std::int64_t i = 1; i < 300; i += 1 + static_cast<std::int64_t>(g() % 4)) {
            idx.push_back(i);
            mu.push_back(static_cast<double>(g() % 9) - 4.0);
            one.push_back(1.0);
        }
        BacktestConfig cfg;
        cfg.policy = static_cast<Policy>(seed % 2);
        cfg.queue = static_cast<QueueModel>(seed % 3);
        cfg.latency_ns = static_cast<std::int64_t>(seed % 5) * 100'000;
        cfg.max_lots = static_cast<std::int32_t>(seed % 4);
        cfg.fee_take = 30;
        cfg.close_at_touch = static_cast<std::int32_t>(seed % 2);
        cfg.max_drawdown = seed % 7 == 0 ? 10'000 : 0;
        const BacktestResult r =
            run_backtest(c, idx.data(), mu.data(), one.data(), one.data(), idx.size(), cfg);
        std::int64_t cash = 0;
        std::int64_t pos = 0;
        for (const FillRecord& f : r.fills) {
            cash -= std::int64_t{f.qty} * f.price + f.fee;
            pos += f.qty;
        }
        CHECK(cash == r.cash);
        CHECK(pos == r.unliquidated);
    }
}

void hostile_bytes() {
    std::mt19937_64 g(11);
    std::uint64_t emitted = 0;
    ItchBook book({"AAAA"}, [&](const EventRecord&) { ++emitted; });
    std::vector<std::uint8_t> dir(39, ' ');
    dir[0] = 'R';
    dir[1] = 0;
    dir[2] = 1;
    std::fill(dir.begin() + 3, dir.begin() + 11, std::uint8_t{0});
    std::fill(dir.begin() + 11, dir.begin() + 15, std::uint8_t{'A'});
    book.on_message(dir.data(), dir.size());
    const char types[] = "SRHAFECXDUPQZ";
    const std::size_t sizes[] = {12, 39, 25, 36, 40, 31, 36, 23, 19, 35, 44, 40, 10};
    std::vector<std::uint8_t> m;
    for (int i = 0; i < 300'000; ++i) {
        const auto k = static_cast<std::size_t>(g() % 13);
        std::size_t n = sizes[k];
        if (g() % 20 == 0) n = static_cast<std::size_t>(g() % 50);
        m.resize(n);
        for (auto& x : m) x = static_cast<std::uint8_t>(g());
        if (n > 0) m[0] = static_cast<std::uint8_t>(types[k]);
        if (n > 2) m[1] = 0, m[2] = 1;
        // Small references, so that executions, cancels and replaces find live orders.
        for (const std::size_t at : {std::size_t{11}, std::size_t{19}}) {
            if (n >= at + 8) std::fill(m.begin() + static_cast<long>(at), m.begin() + static_cast<long>(at) + 7, std::uint8_t{0});
        }
        if (k == 3 && n > 19) m[19] = g() % 2 ? 'B' : 'S';
        book.on_message(m.data(), m.size());
    }
    CHECK(emitted > 1000);
    CHECK(book.stats().malformed > 0);
}

}  // namespace

int main() {
    windows();
    features();
    replay();
    hostile_bytes();
    std::puts("ok");
}
