# Performance

Apple M3, 8 GB, macOS 27, Apple clang 21 `-O3`, on battery. Single thread except where NumPy or Polars
decide otherwise. Implementations are timed round-robin, 25 repeats (3 for Python), medians reported;
`results/benchmarks.json` has minima and maxima. Equality of outputs is asserted before timing. A
fanless laptop on battery is not a benchmark rig: treat differences under 15% as noise.

## Window sums at every event

IWM on 2019-07-30, 73,992 events; 6 windows x 16 integer sums per event.

| implementation | median | events/s |
|---|---:|---:|
| Python, incremental | 1287 ms | 0.057 M |
| NumPy, running totals and binary search | 61.6 ms | 1.20 M |
| Polars rolling, 4 of the 6 windows | 35.2 ms | 2.10 M |
| C++, every window kept up to date | 9.8 ms | 7.6 M |
| C++, running totals | 7.7 ms | 9.6 M |

167x over Python and 8x over NumPy. The Python version is the good one (amortised, incremental), not
the quadratic reference. Polars computes less here and, rolling by time, includes every row of a
timestamp, so it agrees only on the last row of each timestamp.

## The research path: 64 features at sampled rows

| implementation | median |
|---|---:|
| NumPy | 47.7 ms |
| C++ eager | 6.8 ms |
| C++ running totals | 4.6 ms |

10.5x over NumPy, and 1.5x from the choice of window strategy alone.

## Why running totals

The textbook structure adds each event to every window and subtracts it when it leaves: 6 x 16 adds in,
and the same out, per event, whether or not anyone looks. Storing a row of running totals makes the
write 16 adds; a window sum is the difference of two rows, paid only when read. Native per-event cost:

| | read every event | every 8th | every 64th |
|---|---:|---:|---:|
| eager sums | 62 ns | 64 ns | 65 ns |
| running totals, one 128-byte row per event | 57 ns | 29 ns | 23 ns |
| running totals, one column per field | 92 ns | 95 ns | 95 ns |

The advantage is small when every event is read and 2.9x when reads are rare, which is the situation in
this project (about one event in four is sampled).

The column layout was expected to be at least competitive and is clearly worse. It writes 16 separate
streams per event, where the row layout writes one Apple cache line (128 bytes). No hardware counters
were available to attribute that further (they need full Xcode), so the cause is an inference.

Both native strategies make no allocations in the second half of the stream: rings double until they
hold the widest window and then stay.

Latency: p50 23 to 57 ns, p99 27 to 65 ns per event for the row layout. These are means over batches of 64,
because the timer ticks every 41.7 ns, so they understate single-event tails.

## Replay

0.32 ms against 184 ms for the Python reference on the same 20k events with identical fills. 580x, of which a
good part is that the reference reads NumPy scalars one at a time. It was written to be checked against,
not to be fast.

## ITCH

Converting the 124 MiB gzip (9.6 million messages, 12 symbols kept) takes about 0.9 s including
decompression. On synthetic ITCH, where every message concerns a kept symbol, decode, book update and a
216-byte record write run at 2.6 M messages/s. That is slower than a Python loop that only walks frames
and decodes adds (2.9 M/s), a comparison included to show how little of the cost is decoding: output
dominates. TitanExchange rebuilds books from ITCH at over 30 M messages/s; the exporter exists for that.

## Crossing the language boundary

| | µs |
|---|---:|
| empty call | 6.3 |
| one call, 64 rows | 38 |
| 64 calls, one row each | 2066 |

A single-row call replays the stream from its start, so per-row calls are quadratic as well as paying the
6 µs. Arrays are taken without conversion; a wrong dtype is an error rather than a silent copy.

## Memory

Peak resident set of a fresh process: 159 MB after loading, 217 MB with C++, 295 MB with Polars, 302 MB with
NumPy. The whole dense output is 57 MB of that.

## Linux

Nothing here was measured on x86. `docs/scaling.md` lists how to.
