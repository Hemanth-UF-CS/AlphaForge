# AFMD v1

The interface between whatever rebuilds order books and the research code. AlphaForge has its own
ITCH reader; [TitanExchange](https://github.com/Hemanth-UF-CS/TitanExchange) can produce the same
files through `integrations/titan_exporter`. Either project works without the other.

The C++ form is `cpp/include/alphaforge/afmd.hpp`, the NumPy form is `data/afmd.py`.

## File

Little-endian, no padding beyond what is listed.

| part | size | contents |
|---|---:|---|
| header | 64 | `AFMD`, u16 version = 1, u16 depth = 10, u32 header size = 64, u32 record size = 216, u32 price scale = 10000, u32 symbol count, 40 reserved |
| symbol table | 16 x count | u16 locate (0 = never listed), char[8] name, 6 reserved |
| records | 216 x n | one per message that concerns a listed symbol, in feed order |

A reader must reject any other version, depth or record size. Adding a field means a new version.

## Record

| offset | type | field | meaning |
|---:|---|---|---|
| 0 | u64 | ts | nanoseconds since midnight, exchange clock |
| 8 | u64 | seq | position of the message in the whole feed |
| 16 | u64 | ref | order reference, the new one for `U`, 0 if none |
| 24 | u64 | entry_seq | `seq` at which the touched resting order joined its queue (the removed leg for `U`) |
| 32 | i32 | price | resting or added price; print price for `C`, `P`, `Q` |
| 36 | u32 | size | shares added, removed or traded |
| 40 | i32 | old_price | `U`: removed leg. `C`: resting price |
| 44 | u32 | old_size | `U`: removed leg |
| 48 | u32 | flags | 1 continuous trading, 2 non-printable |
| 52 | u16 | locate | |
| 54 | char | type | `A` (A and F), `X`, `D`, `E`, `C`, `U`, `P`, `Q`, `H` |
| 55 | i8 | side | resting side, +1 bid, -1 ask, 0 none |
| 56 | 10 x (i32, u32) | bids | price and displayed shares after the message, best first |
| 136 | 10 x (i32, u32) | asks | |

`entry_seq` is what makes exact queue positions possible: an order is ahead of a hypothetical one
exactly when it joined earlier. A replace is one record, so the state between its two legs is not
visible, as on the feed.

## Equivalence

`tests/test_titan.py` requires the native reader and the TitanExchange exporter to write identical
bytes, on synthetic ITCH in every run and on real BX data when it is present. The two share the
record header and nothing else.
