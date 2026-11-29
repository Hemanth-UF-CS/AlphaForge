// AFMD v1: the market data interface between book builders (the native reader here, or an
// external one such as TitanExchange) and the research code. docs/market-data-interface.md is the
// specification; this header is its C++ form.
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace af {

static_assert(std::endian::native == std::endian::little, "AFMD files are little-endian");

inline constexpr std::uint16_t kAfmdVersion = 1;
inline constexpr int kDepth = 10;

enum EventFlags : std::uint32_t {
    kContinuous = 1U,   // trading state is T, after Q (market open) and before M (market close)
    kNonPrintable = 2U  // execution-with-price marked non-printable
};

struct FileHeader {
    std::array<char, 4> magic{'A', 'F', 'M', 'D'};
    std::uint16_t version{kAfmdVersion};
    std::uint16_t depth{kDepth};
    std::uint32_t header_size{64};
    std::uint32_t record_size{0};
    std::uint32_t price_scale{10000};
    std::uint32_t symbol_count{0};
    std::array<std::uint8_t, 40> reserved{};
};
static_assert(sizeof(FileHeader) == 64);

struct SymbolEntry {
    std::uint16_t locate{0};
    std::array<char, 8> name{};  // space padded
    std::array<std::uint8_t, 6> reserved{};
};
static_assert(sizeof(SymbolEntry) == 16);

struct Level {
    std::int32_t price{0};  // 0 means the level does not exist
    std::uint32_t size{0};
    bool operator==(const Level&) const = default;
};

struct EventRecord {
    std::uint64_t ts{0};         // ns since midnight, exchange clock
    std::uint64_t seq{0};        // ordinal of the message in the feed, all symbols
    std::uint64_t ref{0};        // order reference; the new one for 'U'
    std::uint64_t entry_seq{0};  // seq at which the touched resting order joined its queue
    std::int32_t price{0};       // resting or added price; print price for P, C and Q
    std::uint32_t size{0};
    std::int32_t old_price{0};  // 'U': removed leg. 'C': resting price
    std::uint32_t old_size{0};  // 'U': removed leg
    std::uint32_t flags{0};
    std::uint16_t locate{0};
    char type{0};        // A X D E C U P Q H
    std::int8_t side{0};  // resting side: +1 bid, -1 ask, 0 none
    std::array<Level, kDepth> bids{};
    std::array<Level, kDepth> asks{};
};
static_assert(std::is_trivially_copyable_v<EventRecord>);
static_assert(sizeof(EventRecord) == 56 + 2 * kDepth * 8);

}  // namespace af
