#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "alphaforge/afmd.hpp"
#include "alphaforge/backtest.hpp"
#include "alphaforge/features.hpp"
#include "alphaforge/itch_reader.hpp"

namespace py = pybind11;
using namespace af;

namespace {

template <class T>
using Array = py::array_t<T, py::array::c_style>;

// Arrays are taken without conversion: a silent copy of a multi-million row column would hide
// both the cost and a dtype mistake.
template <class T>
const T* column(const py::dict& d, const char* name, std::size_t& n, bool levels = false) {
    if (!d.contains(name)) throw py::key_error(name);
    const py::object o = d[name];
    if (!Array<T>::check_(o)) {
        throw py::type_error(std::string(name) + ": wrong dtype or not C-contiguous");
    }
    const auto a = py::reinterpret_borrow<Array<T>>(o);
    if (levels) {
        if (a.ndim() != 2 || a.shape(1) != kDepth) throw py::value_error(std::string(name) + ": shape");
    } else if (a.ndim() != 1) {
        throw py::value_error(std::string(name) + ": shape");
    }
    const auto rows = static_cast<std::size_t>(a.shape(0));
    if (n == static_cast<std::size_t>(-1)) n = rows;
    if (rows != n) throw py::value_error(std::string(name) + ": length differs");
    return a.data();
}

EventColumns columns(const py::dict& d) {
    EventColumns c;
    std::size_t n = static_cast<std::size_t>(-1);
    c.ts = column<std::int64_t>(d, "ts", n);
    c.type = column<std::uint8_t>(d, "type", n);
    c.side = column<std::int8_t>(d, "side", n);
    c.price = column<std::int32_t>(d, "price", n);
    c.size = column<std::int64_t>(d, "size", n);
    c.old_price = column<std::int32_t>(d, "old_price", n);
    c.old_size = column<std::int64_t>(d, "old_size", n);
    c.flags = column<std::uint32_t>(d, "flags", n);
    c.entry_seq = column<std::int64_t>(d, "entry_seq", n);
    c.seq = column<std::int64_t>(d, "seq", n);
    c.bid_px = column<std::int32_t>(d, "bid_px", n, true);
    c.bid_sz = column<std::int64_t>(d, "bid_sz", n, true);
    c.ask_px = column<std::int32_t>(d, "ask_px", n, true);
    c.ask_sz = column<std::int64_t>(d, "ask_sz", n, true);
    c.n = n;
    return c;
}

py::dict stats_dict(const ReadStats& s) {
    py::dict d;
    d["messages"] = s.messages;
    d["bytes"] = s.bytes;
    d["records"] = s.records;
    d["malformed"] = s.malformed;
    d["unknown_order"] = s.unknown_order;
    d["over_reduction"] = s.over_reduction;
    d["duplicate_ref"] = s.duplicate_ref;
    d["time_regression"] = s.time_regression;
    d["last_ts"] = s.last_ts;
    d["truncated"] = s.truncated;
    return d;
}

template <class Windows>
Array<double> features(const py::dict& d, const Array<std::int64_t>& sample, std::int64_t open_ts) {
    const EventColumns c = columns(d);
    const auto n = static_cast<std::size_t>(sample.size());
    const std::int64_t* s = sample.data();
    for (std::size_t k = 0; k < n; ++k) {
        if (s[k] < 0 || static_cast<std::size_t>(s[k]) >= c.n || (k > 0 && s[k] <= s[k - 1])) {
            throw py::value_error("sample indices must be increasing and in range");
        }
    }
    Array<double> out({n, feature_count()});
    double* p = out.mutable_data();
    {
        py::gil_scoped_release release;
        compute_features<Windows>(c, s, n, open_ts, p);
    }
    return out;
}

template <class Windows>
Array<std::int64_t> sums(const py::dict& d) {
    const EventColumns c = columns(d);
    Array<std::int64_t> out({c.n, kWindows, static_cast<std::size_t>(kIncs)});
    std::int64_t* p = out.mutable_data();
    {
        py::gil_scoped_release release;
        window_sums<Windows>(c, p);
    }
    return out;
}

template <class T>
T get(const py::dict& d, const char* k, T fallback) {
    return d.contains(k) ? d[k].cast<T>() : fallback;
}

BacktestConfig parse_config(const py::dict& d) {
    static const char* known[] = {"latency_ns",    "tick",        "fee_take",     "fee_make",
                                  "lot",           "max_lots",    "policy",       "queue",
                                  "threshold",     "cost_mult",   "unc_mult",     "risk_aversion",
                                  "slip_ticks",    "half_spread", "skew",         "alpha_weight",
                                  "max_drawdown",  "close_at_touch"};
    for (const auto& kv : d) {
        const auto key = kv.first.cast<std::string>();
        bool ok = false;
        for (const char* k : known) ok |= key == k;
        if (!ok) throw py::key_error("unknown backtest option " + key);
    }
    BacktestConfig c;
    c.latency_ns = get(d, "latency_ns", c.latency_ns);
    c.tick = get(d, "tick", c.tick);
    c.fee_take = get(d, "fee_take", c.fee_take);
    c.fee_make = get(d, "fee_make", c.fee_make);
    c.lot = get(d, "lot", c.lot);
    c.max_lots = get(d, "max_lots", c.max_lots);
    c.policy = static_cast<Policy>(get(d, "policy", 0));
    c.queue = static_cast<QueueModel>(get(d, "queue", 1));
    c.threshold = get(d, "threshold", c.threshold);
    c.cost_mult = get(d, "cost_mult", c.cost_mult);
    c.unc_mult = get(d, "unc_mult", c.unc_mult);
    c.risk_aversion = get(d, "risk_aversion", c.risk_aversion);
    c.slip_ticks = get(d, "slip_ticks", c.slip_ticks);
    c.half_spread = get(d, "half_spread", c.half_spread);
    c.skew = get(d, "skew", c.skew);
    c.alpha_weight = get(d, "alpha_weight", c.alpha_weight);
    c.close_at_touch = get(d, "close_at_touch", c.close_at_touch);
    c.max_drawdown = get(d, "max_drawdown", c.max_drawdown);
    return c;
}

template <class T>
Array<T> to_array(const std::vector<T>& v) {
    Array<T> a(static_cast<py::ssize_t>(v.size()));
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

py::dict backtest(const py::dict& d, const Array<std::int64_t>& idx, const Array<double>& mu,
                  const Array<double>& sigma, const Array<double>& unc, const py::dict& config) {
    const EventColumns c = columns(d);
    const auto n = static_cast<std::size_t>(idx.size());
    for (const py::ssize_t m : {mu.size(), sigma.size(), unc.size()}) {
        if (static_cast<std::size_t>(m) != n) throw py::value_error("decision arrays differ in length");
    }
    const BacktestConfig cfg = parse_config(config);
    const std::int64_t* pi = idx.data();
    const double* pm = mu.data();
    const double* ps = sigma.data();
    const double* pu = unc.data();
    BacktestResult r;
    {
        py::gil_scoped_release release;
        r = run_backtest(c, pi, pm, ps, pu, n, cfg);
    }
    py::dict out;
    py::dict fills;
    const auto pick = [&](const char* name, auto member) {
        using T = std::remove_cvref_t<decltype(r.fills[0].*member)>;
        Array<std::int64_t> a(static_cast<py::ssize_t>(r.fills.size()));
        std::int64_t* p = a.mutable_data();
        for (const FillRecord& f : r.fills) *p++ = static_cast<std::int64_t>(static_cast<T>(f.*member));
        fills[name] = a;
    };
    pick("ts", &FillRecord::ts);
    pick("event", &FillRecord::event);
    pick("decision", &FillRecord::decision);
    pick("mid2", &FillRecord::mid2);
    pick("decision_mid2", &FillRecord::decision_mid2);
    pick("price", &FillRecord::price);
    pick("qty", &FillRecord::qty);
    pick("maker", &FillRecord::maker);
    pick("fee", &FillRecord::fee);
    out["fills"] = fills;
    out["equity2"] = to_array(r.equity2);
    out["position"] = to_array(r.position);
    out["cash"] = r.cash;
    out["fees"] = r.fees;
    out["final_equity"] = r.final_equity;
    out["orders"] = r.orders;
    out["requested"] = r.requested;
    out["filled"] = r.filled;
    out["rejected"] = r.rejected;
    out["killed"] = r.killed;
    out["unliquidated"] = r.unliquidated;
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.attr("AFMD_VERSION") = kAfmdVersion;
    m.attr("DEPTH") = kDepth;
    m.attr("RECORD_SIZE") = sizeof(EventRecord);
    m.attr("CLOCK_WINDOWS") = std::vector<std::int64_t>(kClockWindows.begin(), kClockWindows.end());
    m.attr("EVENT_WINDOWS") = std::vector<std::size_t>(kEventWindows.begin(), kEventWindows.end());
    m.def(
        "convert_itch",
        [](const std::string& in, const std::string& out, const std::vector<std::string>& symbols,
           std::uint64_t limit) {
            ReadStats s;
            {
                py::gil_scoped_release release;
                s = convert_itch(in, out, symbols, limit);
            }
            return stats_dict(s);
        },
        py::arg("path"), py::arg("out"), py::arg("symbols"), py::arg("max_messages") = 0);
    m.def(
        "scan_itch",
        [](const std::string& in, std::uint64_t from, std::uint64_t to) {
            ReadStats s;
            std::vector<SymbolCount> v;
            {
                py::gil_scoped_release release;
                v = scan_itch(in, from, to, s);
            }
            py::list rows;
            for (const auto& c : v) rows.append(py::make_tuple(c.symbol, c.messages, c.executions, c.shares));
            return py::make_tuple(rows, stats_dict(s));
        },
        py::arg("path"), py::arg("from_ns"), py::arg("to_ns"));
    m.def("feature_names", &feature_names);
    m.def("features", &features<PrefixWindows>, py::arg("events"), py::arg("sample"),
          py::arg("open_ts"));
    m.def("features_eager", &features<EagerWindows>, py::arg("events"), py::arg("sample"),
          py::arg("open_ts"));
    m.def("window_sums", &sums<PrefixWindows>);
    m.def("window_sums_eager", &sums<EagerWindows>);
    m.def("backtest", &backtest, py::arg("events"), py::arg("decision_idx"), py::arg("mu"),
          py::arg("sigma"), py::arg("unc"), py::arg("config"));
}
