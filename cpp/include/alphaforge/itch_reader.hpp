#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "alphaforge/afmd.hpp"

namespace af {

struct ReadStats {
    std::uint64_t messages{0};
    std::uint64_t bytes{0};
    std::uint64_t records{0};
    std::uint64_t malformed{0};  // bad length for its type, or bad side
    std::uint64_t unknown_order{0};
    std::uint64_t over_reduction{0};
    std::uint64_t duplicate_ref{0};
    std::uint64_t time_regression{0};
    std::uint64_t last_ts{0};
    bool truncated{false};  // input ended inside a message or a gzip member
};

// Plain map-based ITCH 5.0 reader for a chosen set of symbols. It favours being easy to check over
// speed: decoding the input gzip is the bottleneck, and TitanExchange exists for the fast path.
class ItchBook {
  public:
    using Sink = std::function<void(const EventRecord&)>;

    ItchBook(std::vector<std::string> symbols, Sink sink);

    // One message payload, without the length prefix.
    void on_message(const std::uint8_t* p, std::size_t n);
    [[nodiscard]] const ReadStats& stats() const { return stats_; }
    [[nodiscard]] ReadStats& stats() { return stats_; }
    [[nodiscard]] const std::map<std::uint16_t, std::string>& locates() const { return tracked_; }

  private:
    struct Order {
        std::uint16_t locate;
        std::int8_t side;
        std::int32_t price;
        std::uint32_t size;
        std::uint64_t entry_seq;
    };
    struct Book {
        std::map<std::int32_t, std::uint64_t, std::greater<>> bids;
        std::map<std::int32_t, std::uint64_t> asks;
        bool trading{false};
    };

    void add(std::uint64_t ref, const Order& o);
    void reduce(std::uint64_t ref, std::uint32_t shares, EventRecord& r);
    void level(Book& b, std::int8_t side, std::int32_t price, std::int64_t delta);
    void emit(EventRecord& r);

    std::vector<std::string> wanted_;
    Sink sink_;
    std::map<std::uint16_t, std::string> tracked_;
    std::unordered_map<std::uint16_t, Book> books_;
    std::unordered_map<std::uint64_t, Order> orders_;
    ReadStats stats_;
    bool open_{false};
    std::uint64_t seq_{0};
};

// Streams a BinaryFILE ITCH file (plain or gzip, possibly truncated) into an AFMD file.
// `max_messages` of 0 means all.
ReadStats convert_itch(const std::string& in, const std::string& out,
                       const std::vector<std::string>& symbols, std::uint64_t max_messages = 0);

struct SymbolCount {
    std::string symbol;
    std::uint64_t messages{0};
    std::uint64_t executions{0};
    std::uint64_t shares{0};
};
// Activity per symbol between two times, used to choose a universe.
std::vector<SymbolCount> scan_itch(const std::string& in, std::uint64_t from_ns,
                                   std::uint64_t to_ns, ReadStats& stats);

}  // namespace af
