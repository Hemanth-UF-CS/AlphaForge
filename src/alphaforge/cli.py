"""alphaforge <command>: data preparation and experiment entry points."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="alphaforge")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download raw market data (about 305 MB)")
    sub.add_parser("prepare", help="convert raw data into the Parquet store")
    sub.add_parser("describe", help="per-symbol statistics of the development day")
    run = sub.add_parser("run", help="run an experiment config")
    run.add_argument("config", nargs="+")
    sub.add_parser("demo", help="whole pipeline on synthetic data")
    sub.add_parser("benchmark", help="Python, NumPy, Polars and C++ on the same inputs")
    fin = sub.add_parser("final", help="evaluate the frozen configuration on the test day")
    fin.add_argument("--again", action="store_true", help="rerun; the ledger records it")
    sub.add_parser("report", help="redraw figures and tables from recorded runs")
    a = p.parse_args(argv)
    if a.cmd in ("fetch", "prepare", "describe"):
        from alphaforge.data import prepare

        if a.cmd == "fetch":
            prepare.fetch()
        elif a.cmd == "prepare":
            for day in prepare.load_config()["itch"]["days"]:
                m = prepare.prepare_itch(day)
                print(
                    day, m["reader"]["messages"], "messages,", sum(m["rows"].values()), "rows kept"
                )
            prepare.prepare_fi2010()
        else:
            print(prepare.describe())
    elif a.cmd == "run":
        from alphaforge.experiments import runner

        for c in a.config:
            runner.run_config(c)
    elif a.cmd == "demo":
        from alphaforge.experiments import demo

        demo.demo()
    elif a.cmd == "benchmark":
        from alphaforge.experiments import benchmark

        print(benchmark.benchmark())
    elif a.cmd == "final":
        from alphaforge.experiments import final

        print(final.final(a.again))
    else:
        from alphaforge.experiments import report

        report.build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
