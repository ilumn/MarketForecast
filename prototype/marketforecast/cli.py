import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .bars import BAR_TYPES, activity_summary, build_bars, prepare_source


DATA = Path(__file__).resolve().parents[1] / "data"


def write_csv(frame, path):
    with NamedTemporaryFile(dir=path.parent, suffix="".join(path.suffixes), delete=False) as handle:
        temp = Path(handle.name)
    try:
        frame.to_csv(temp, index=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run(argv=None):
    parser = argparse.ArgumentParser(description="Build market bars and test forecasts in time order.")
    commands = parser.add_subparsers(dest="command", required=True)
    bars_cmd = commands.add_parser("bars", help="Export completed OHLC bars.")
    test_cmd = commands.add_parser("backtest", help="Compare forecasts on held-out bars.")
    for cmd in (bars_cmd, test_cmd):
        cmd.add_argument("--ticker", help="Bundled ticker (default META) or symbol to select from a CSV.")
        cmd.add_argument("--input", type=Path, help="Read a candle or trade CSV instead of the bundled file.")
        cmd.add_argument("--bar-type", choices=BAR_TYPES, default="time")
        cmd.add_argument("--threshold", type=float, help="Shares, dollars, trades, or percent range per bar.")
        cmd.add_argument("--activity", action="store_true", help="Report quiet and busy clock intervals by volume.")
    bars_cmd.add_argument("--output", type=Path, required=True, help="Destination CSV for completed bars.")
    test_cmd.add_argument("--horizon", type=int, default=1, help="Completed bars ahead (default 1).")
    test_cmd.add_argument("--folds", type=int, default=1, help="Expanding training windows over the holdout.")
    test_cmd.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of origin timestamps held out.")
    test_cmd.add_argument("--predictions", type=Path, help="Write dated forecasts and baselines to this CSV.")
    args = parser.parse_args(argv)

    try:
        ticker = args.ticker
        path = args.input
        if path is None:
            ticker = (ticker or "META").upper()
            path = DATA / f"{ticker}.csv"
        output = args.output if args.command == "bars" else args.predictions
        if output and output.resolve() == path.resolve():
            raise ValueError("Choose an output file different from the input CSV.")
        frame = pd.read_csv(path, keep_default_na=False, dtype={"ticker": str, "Ticker": str, "TICKER": str})
        source = prepare_source(frame, ticker)
        bars = build_bars(source, args.bar_type, args.threshold)
        used = int(bars["source_rows"].sum())
        print(f"{source['ticker'].iat[0]}: {len(source)} source rows, {len(bars)} completed "
              f"{args.bar_type} bars, {len(source) - used} trailing rows excluded.")
        if args.activity:
            clock = bars if args.bar_type == "time" else build_bars(source)
            print("Activity by source clock interval (shares of total volume and absolute return)")
            print(activity_summary(clock).to_string(float_format=lambda value: f"{value:.1%}", na_rep="n/a"))
        result = bars
        if args.command == "backtest":
            from .backtest import backtest, score

            result = backtest(bars, args.horizon, args.test_fraction, args.folds)
            print(f"{len(result)} out-of-sample forecasts, {args.horizon}-bar horizon, {args.folds} fold(s).")
            print(score(result).to_string(float_format=lambda value: f"{value:.4f}", na_rep="n/a"))
        if output:
            write_csv(result, output)
    except (OSError, ValueError) as err:
        parser.exit(2, f"{parser.prog}: {err}\n")
