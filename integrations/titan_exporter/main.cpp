// TitanExchange book builder -> AFMD v1.
//   gunzip -c day.gz | titan_export OUT.afmd SYM [SYM...]
// Produces the same bytes as alphaforge._core.convert_itch; tests/test_titan.py checks that.
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "alphaforge/afmd.hpp"
#include "titan/marketdata/itch/book_builder.hpp"
#include "titan/marketdata/itch/codec.hpp"
#include "titan/marketdata/itch/framing.hpp"

namespace {

using namespace titan::itch;

class Exporter {
  public:
    Exporter(std::FILE* out, std::vector<std::string> symbols)
        : out_(out), symbols_(std::move(symbols)), table_(symbols_.size()) {}

    std::uint64_t seq{0};
    std::uint64_t records{0};

    template <class M>
    void on(const M& m) {
        book_.on(m);
        if constexpr (requires { handle(m); }) handle(m);
    }

    std::vector<af::SymbolEntry> table() const {
        auto t = table_;
        for (std::size_t i = 0; i < t.size(); ++i) {
            t[i].name.fill(' ');
            std::copy_n(symbols_[i].begin(), std::min<std::size_t>(8, symbols_[i].size()),
                        t[i].name.begin());
        }
        return t;
    }
    const Anomalies& anomalies() const { return book_.feed().anomalies; }

  private:
    // The builder keeps its order store private, and AFMD also needs each order's queue entry
    // point, so the exported symbols' orders are tracked alongside it.
    struct Order {
        std::int8_t side;
        std::int32_t price;
        std::uint32_t size;
        std::uint64_t entry;
    };

    void handle(const SystemEvent& m) {
        if (m.code == 'Q') open_ = true;
        if (m.code == 'M') open_ = false;
    }
    void handle(const StockDirectory& m) {
        std::string s(m.stock.begin(), m.stock.end());
        s.erase(s.find_last_not_of(' ') + 1);
        const auto it = std::find(symbols_.begin(), symbols_.end(), s);
        if (it == symbols_.end()) return;
        tracked_[m.h.locate] = false;
        table_[static_cast<std::size_t>(it - symbols_.begin())].locate = m.h.locate;
    }
    void handle(const TradingAction& m) {
        if (!tracked(m.h)) return;
        tracked_[m.h.locate] = m.state == 'T';
        af::EventRecord r = start(m.h, 'H');
        emit(r);
    }
    void handle(const AddOrder& m) { add(m); }
    void handle(const AddOrderMpid& m) { add(m); }
    void handle(const OrderExecuted& m) { reduce(m.h, 'E', m.ref, m.shares); }
    void handle(const OrderCancel& m) { reduce(m.h, 'X', m.ref, m.shares); }
    void handle(const OrderDelete& m) { reduce(m.h, 'D', m.ref, ~0U); }
    void handle(const OrderExecutedPrice& m) {
        const auto price = static_cast<std::int32_t>(m.price);
        reduce(m.h, 'C', m.ref, m.shares, &price, m.printable != 'Y');
    }
    void handle(const OrderReplace& m) {
        const auto it = find(m.h, m.ref);
        if (it == orders_.end()) return;
        const Order old = it->second;
        orders_.erase(it);
        af::EventRecord r = start(m.h, 'U');
        r.side = old.side;
        r.old_price = old.price;
        r.old_size = old.size;
        r.entry_seq = old.entry;
        r.ref = m.new_ref;
        r.size = m.shares;
        r.price = static_cast<std::int32_t>(m.price);
        orders_[m.new_ref] = {old.side, r.price, r.size, seq};
        emit(r);
    }
    void handle(const Trade& m) {
        if (!tracked(m.h)) return;
        af::EventRecord r = start(m.h, 'P');
        r.side = m.side == 'B' ? 1 : -1;
        r.size = m.shares;
        r.price = static_cast<std::int32_t>(m.price);
        emit(r);
    }
    void handle(const CrossTrade& m) {
        if (!tracked(m.h)) return;
        af::EventRecord r = start(m.h, 'Q');
        r.size = static_cast<std::uint32_t>(std::min<std::uint64_t>(m.shares, 0xffffffffU));
        r.price = static_cast<std::int32_t>(m.price);
        emit(r);
    }

    template <class M>
    void add(const M& m) {
        if (!tracked(m.h)) return;
        af::EventRecord r = start(m.h, 'A');
        r.ref = m.ref;
        r.side = m.side == 'B' ? 1 : -1;
        r.size = m.shares;
        r.price = static_cast<std::int32_t>(m.price);
        r.entry_seq = seq;
        orders_[m.ref] = {r.side, r.price, r.size, seq};
        emit(r);
    }
    void reduce(const Header& h, char type, std::uint64_t ref, std::uint32_t shares,
                const std::int32_t* print = nullptr, bool hidden = false) {
        const auto it = find(h, ref);
        if (it == orders_.end()) return;
        Order& o = it->second;
        shares = std::min(shares, o.size);
        af::EventRecord r = start(h, type);
        r.ref = ref;
        r.side = o.side;
        r.entry_seq = o.entry;
        r.size = shares;
        r.price = o.price;
        if (print != nullptr) {
            r.old_price = o.price;
            r.price = *print;
            if (hidden) r.flags |= af::kNonPrintable;
        }
        o.size -= shares;
        if (o.size == 0) orders_.erase(it);
        emit(r);
    }

    bool tracked(const Header& h) const { return tracked_.contains(h.locate); }
    std::unordered_map<std::uint64_t, Order>::iterator find(const Header& h, std::uint64_t ref) {
        return tracked(h) ? orders_.find(ref) : orders_.end();
    }
    af::EventRecord start(const Header& h, char type) const {
        af::EventRecord r;
        r.ts = h.timestamp;
        r.seq = seq;
        r.locate = h.locate;
        r.type = type;
        return r;
    }
    void emit(af::EventRecord& r) {
        const auto copy = [&](titan::Side s, auto& levels) {
            std::size_t i = 0;
            for (const auto& l : book_.depth(r.locate, s, af::kDepth)) {
                levels[i++] = {l.price.v,
                               static_cast<std::uint32_t>(l.qty)};
            }
        };
        copy(titan::Side::Buy, r.bids);
        copy(titan::Side::Sell, r.asks);
        if (open_ && tracked_[r.locate]) r.flags |= af::kContinuous;
        std::fwrite(&r, sizeof r, 1, out_);
        ++records;
    }

    std::FILE* out_;
    std::vector<std::string> symbols_;
    std::vector<af::SymbolEntry> table_;
    BookBuilder book_;
    std::map<std::uint16_t, bool> tracked_;  // locate -> in trading state T
    std::unordered_map<std::uint64_t, Order> orders_;
    bool open_{false};
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: titan_export OUT.afmd SYMBOL [SYMBOL...] < itch\n");
        return 2;
    }
    std::FILE* out = std::fopen(argv[1], "wb");
    if (out == nullptr) {
        std::perror(argv[1]);
        return 1;
    }
    std::vector<std::string> symbols(argv + 2, argv + argc);
    af::FileHeader h;
    h.record_size = sizeof(af::EventRecord);
    h.symbol_count = static_cast<std::uint32_t>(symbols.size());
    Exporter ex(out, symbols);
    const auto head = [&] {
        std::fwrite(&h, sizeof h, 1, out);
        const auto t = ex.table();
        std::fwrite(t.data(), sizeof t[0], t.size(), out);
    };
    head();
    FrameReader reader(STDIN_FILENO);
    std::span<const std::byte> msg;
    while (reader.next(msg) == FrameStatus::Message) {
        decode(msg, ex);
        ++ex.seq;
    }
    std::rewind(out);
    head();
    const bool ok = std::fclose(out) == 0;
    std::fprintf(stderr, "messages %llu records %llu anomalies %llu\n",
                 static_cast<unsigned long long>(ex.seq),
                 static_cast<unsigned long long>(ex.records),
                 static_cast<unsigned long long>(ex.anomalies().total()));
    return ok ? 0 : 1;
}
