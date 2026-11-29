#include "alphaforge/itch_reader.hpp"

#include <zlib.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace af {
namespace {

std::uint16_t be16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] << 8 | p[1]); }
std::uint32_t be32(const std::uint8_t* p) {
    return std::uint32_t{be16(p)} << 16 | be16(p + 2);
}
std::uint64_t be48(const std::uint8_t* p) {
    return std::uint64_t{be16(p)} << 32 | be32(p + 2);
}
std::uint64_t be64(const std::uint8_t* p) {
    return std::uint64_t{be32(p)} << 32 | be32(p + 4);
}

// Payload sizes from the ITCH 5.0 specification, 0 for types this reader ignores.
std::size_t expected(std::uint8_t type) {
    switch (type) {
        case 'S': return 12;
        case 'R': return 39;
        case 'H': return 25;
        case 'A': return 36;
        case 'F': return 40;
        case 'E': return 31;
        case 'C': return 36;
        case 'X': return 23;
        case 'D': return 19;
        case 'U': return 35;
        case 'P': return 44;
        case 'Q': return 40;
        default: return 0;
    }
}

std::string trim(const std::uint8_t* p) {
    std::string s(reinterpret_cast<const char*>(p), 8);
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}

struct GzClose {
    void operator()(gzFile_s* f) const { gzclose(f); }
};
struct FileClose {
    void operator()(std::FILE* f) const { std::fclose(f); }
};

// gzread also reads uncompressed files. A range-request prefix of a .gz ends without its trailer,
// which zlib reports as an error after handing over everything it could decode.
class Frames {
  public:
    explicit Frames(const std::string& path) : f_(gzopen(path.c_str(), "rb")) {
        if (!f_) throw std::runtime_error("cannot open " + path);
        gzbuffer(f_.get(), 1U << 18);
    }
    // False at the end; `truncated` says whether the end was clean.
    bool next(const std::uint8_t*& p, std::size_t& n) {
        if (!need(2)) return false;
        n = be16(buf_.data() + pos_);
        if (n == 0) return false;
        if (!need(2 + n)) return false;
        p = buf_.data() + pos_ + 2;
        pos_ += 2 + n;
        bytes += 2 + n;
        return true;
    }
    std::uint64_t bytes{0};
    bool truncated{false};

  private:
    bool need(std::size_t k) {
        while (end_ - pos_ < k) {
            if (eof_) {
                truncated |= end_ != pos_;
                return false;
            }
            std::copy(buf_.begin() + static_cast<std::ptrdiff_t>(pos_),
                      buf_.begin() + static_cast<std::ptrdiff_t>(end_), buf_.begin());
            end_ -= pos_;
            pos_ = 0;
            const int got = gzread(f_.get(), buf_.data() + end_,
                                   static_cast<unsigned>(buf_.size() - end_));
            if (got <= 0) {
                int err = Z_OK;
                gzerror(f_.get(), &err);
                truncated |= got < 0 || err != Z_OK;
                eof_ = true;
            } else {
                end_ += static_cast<std::size_t>(got);
            }
        }
        return true;
    }
    std::unique_ptr<gzFile_s, GzClose> f_;
    std::vector<std::uint8_t> buf_ = std::vector<std::uint8_t>(1U << 20);
    std::size_t pos_{0};
    std::size_t end_{0};
    bool eof_{false};
};

}  // namespace

ItchBook::ItchBook(std::vector<std::string> symbols, Sink sink)
    : wanted_(std::move(symbols)), sink_(std::move(sink)) {}

void ItchBook::level(Book& b, std::int8_t side, std::int32_t price, std::int64_t delta) {
    const auto apply = [&](auto& m) {
        auto it = m.try_emplace(price, 0).first;
        it->second = static_cast<std::uint64_t>(static_cast<std::int64_t>(it->second) + delta);
        if (it->second == 0) m.erase(it);
    };
    if (side > 0) {
        apply(b.bids);
    } else {
        apply(b.asks);
    }
}

void ItchBook::add(std::uint64_t ref, const Order& o) {
    if (!orders_.emplace(ref, o).second) {
        ++stats_.duplicate_ref;
        return;
    }
    level(books_[o.locate], o.side, o.price, o.size);
}

void ItchBook::reduce(std::uint64_t ref, std::uint32_t shares, EventRecord& r) {
    const auto it = orders_.find(ref);
    Order& o = it->second;
    if (shares > o.size) {
        ++stats_.over_reduction;
        shares = o.size;
    }
    r.side = o.side;
    r.entry_seq = o.entry_seq;
    r.size = shares;
    r.price = o.price;
    level(books_[o.locate], o.side, o.price, -static_cast<std::int64_t>(shares));
    o.size -= shares;
    if (o.size == 0) orders_.erase(it);
}

void ItchBook::emit(EventRecord& r) {
    const Book& b = books_[r.locate];
    int i = 0;
    for (auto it = b.bids.begin(); it != b.bids.end() && i < kDepth; ++it, ++i) {
        r.bids[i] = {it->first, static_cast<std::uint32_t>(it->second)};
    }
    i = 0;
    for (auto it = b.asks.begin(); it != b.asks.end() && i < kDepth; ++it, ++i) {
        r.asks[i] = {it->first, static_cast<std::uint32_t>(it->second)};
    }
    if (open_ && b.trading) r.flags |= kContinuous;
    ++stats_.records;
    sink_(r);
}

void ItchBook::on_message(const std::uint8_t* p, std::size_t n) {
    const std::uint64_t seq = seq_++;
    ++stats_.messages;
    if (n == 0) return;
    const std::uint8_t type = p[0];
    const std::size_t want = expected(type);
    if (want == 0) return;
    if (n != want) {
        ++stats_.malformed;
        return;
    }
    const std::uint16_t locate = be16(p + 1);
    const std::uint64_t ts = be48(p + 5);
    if (ts < stats_.last_ts) ++stats_.time_regression;
    stats_.last_ts = ts;
    if (type == 'S') {
        if (p[11] == 'Q') open_ = true;
        if (p[11] == 'M') open_ = false;
        return;
    }
    if (type == 'R') {
        const std::string name = trim(p + 11);
        if (std::find(wanted_.begin(), wanted_.end(), name) != wanted_.end()) {
            tracked_[locate] = name;
        }
        return;
    }
    if (!tracked_.contains(locate)) return;

    EventRecord r;
    r.ts = ts;
    r.seq = seq;
    r.locate = locate;
    r.type = static_cast<char>(type);
    switch (type) {
        case 'H':
            books_[locate].trading = p[19] == 'T';
            r.side = 0;
            break;
        case 'A':
        case 'F': {
            if (p[19] != 'B' && p[19] != 'S') {
                ++stats_.malformed;
                return;
            }
            r.type = 'A';
            r.ref = be64(p + 11);
            r.side = p[19] == 'B' ? 1 : -1;
            r.size = be32(p + 20);
            r.price = static_cast<std::int32_t>(be32(p + 32));
            r.entry_seq = seq;
            add(r.ref, {locate, r.side, r.price, r.size, seq});
            break;
        }
        case 'E':
        case 'C':
        case 'X':
        case 'D': {
            r.ref = be64(p + 11);
            const auto it = orders_.find(r.ref);
            if (it == orders_.end() || it->second.locate != locate) {
                ++stats_.unknown_order;
                return;
            }
            const std::uint32_t shares = type == 'D' ? it->second.size : be32(p + 19);
            reduce(r.ref, shares, r);
            if (type == 'C') {
                if (p[31] != 'Y') r.flags |= kNonPrintable;
                r.old_price = r.price;
                r.price = static_cast<std::int32_t>(be32(p + 32));
            }
            break;
        }
        case 'U': {
            const std::uint64_t old_ref = be64(p + 11);
            const auto it = orders_.find(old_ref);
            if (it == orders_.end() || it->second.locate != locate) {
                ++stats_.unknown_order;
                return;
            }
            EventRecord leg;
            reduce(old_ref, it->second.size, leg);
            r.side = leg.side;
            r.old_price = leg.price;
            r.old_size = leg.size;
            r.entry_seq = leg.entry_seq;
            r.ref = be64(p + 19);
            r.size = be32(p + 27);
            r.price = static_cast<std::int32_t>(be32(p + 31));
            add(r.ref, {locate, r.side, r.price, r.size, seq});
            break;
        }
        case 'P':
            r.side = p[19] == 'B' ? 1 : -1;
            r.size = be32(p + 20);
            r.price = static_cast<std::int32_t>(be32(p + 32));
            break;
        case 'Q':
            r.size = static_cast<std::uint32_t>(std::min<std::uint64_t>(be64(p + 11), 0xffffffffU));
            r.price = static_cast<std::int32_t>(be32(p + 27));
            break;
        default:
            return;
    }
    emit(r);
}

ReadStats convert_itch(const std::string& in, const std::string& out,
                       const std::vector<std::string>& symbols, std::uint64_t max_messages) {
    Frames frames(in);
    std::unique_ptr<std::FILE, FileClose> f(std::fopen(out.c_str(), "wb"));
    if (!f) throw std::runtime_error("cannot create " + out);
    const auto put = [&](const void* p, std::size_t n) {
        if (std::fwrite(p, 1, n, f.get()) != n) throw std::runtime_error("short write to " + out);
    };

    // The symbol table sits before the records but is only known once the directory messages have
    // been seen, so its slots are reserved now and filled in at the end.
    FileHeader h;
    h.record_size = sizeof(EventRecord);
    h.symbol_count = static_cast<std::uint32_t>(symbols.size());
    put(&h, sizeof h);
    std::vector<SymbolEntry> table(symbols.size());
    for (std::size_t i = 0; i < symbols.size(); ++i) {
        table[i].name.fill(' ');
        std::copy_n(symbols[i].begin(), std::min<std::size_t>(8, symbols[i].size()),
                    table[i].name.begin());
    }
    put(table.data(), table.size() * sizeof(SymbolEntry));

    ItchBook book(symbols, [&](const EventRecord& r) { put(&r, sizeof r); });
    const std::uint8_t* p = nullptr;
    std::size_t n = 0;
    while ((max_messages == 0 || book.stats().messages < max_messages) && frames.next(p, n)) {
        book.on_message(p, n);
    }
    for (const auto& [loc, name] : book.locates()) {
        const auto it = std::find(symbols.begin(), symbols.end(), name);
        table[static_cast<std::size_t>(it - symbols.begin())].locate = loc;
    }
    if (std::fseek(f.get(), sizeof h, SEEK_SET) != 0) throw std::runtime_error("seek failed");
    put(table.data(), table.size() * sizeof(SymbolEntry));
    ReadStats s = book.stats();
    s.bytes = frames.bytes;
    s.truncated = frames.truncated;
    return s;
}

std::vector<SymbolCount> scan_itch(const std::string& in, std::uint64_t from_ns,
                                   std::uint64_t to_ns, ReadStats& stats) {
    Frames frames(in);
    std::vector<SymbolCount> by_locate(65536);
    const std::uint8_t* p = nullptr;
    std::size_t n = 0;
    while (frames.next(p, n)) {
        ++stats.messages;
        if (n < 11) continue;
        SymbolCount& c = by_locate[be16(p + 1)];
        const std::uint64_t ts = be48(p + 5);
        stats.last_ts = ts;
        if (p[0] == 'R' && n == 39) c.symbol = trim(p + 11);
        if (ts < from_ns || ts >= to_ns) continue;
        ++c.messages;
        if ((p[0] == 'E' && n == 31) || (p[0] == 'C' && n == 36)) {
            ++c.executions;
            c.shares += be32(p + 19);
        }
    }
    stats.bytes = frames.bytes;
    stats.truncated = frames.truncated;
    std::erase_if(by_locate, [](const SymbolCount& c) { return c.symbol.empty(); });
    std::stable_sort(by_locate.begin(), by_locate.end(),
                     [](const auto& a, const auto& b) { return a.messages > b.messages; });
    return by_locate;
}

}  // namespace af
