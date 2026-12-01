import unittest

import numpy as np
import pandas as pd

from prototype.marketforecast.bars import activity_summary, build_bars, prepare_source


def candles():
    return pd.DataFrame({
        "ticker": "XYZ",
        "date": pd.date_range("2024-01-01", periods=5),
        "open": [100, 101, 103, 102, 99], "high": [102, 104, 106, 104, 103],
        "low": [99, 100, 102, 100, 98], "close": [101, 103, 105, 101, 100],
        "volume": [4, 6, 25, 3, 2], "trade_count": [2, 3, 10, 1, 1],
        "vwap": [100, 102, 104, 101, 100],
    })


def trades():
    return pd.DataFrame({
        "timestamp": ["2024-06-03T09:30:10-04:00", "2024-06-03T09:30:10-04:00",
                      "2024-06-03T09:30:40-04:00", "2024-06-03T09:32:00-04:00"],
        "price": [10, 11, 12, 8], "size": [1, 2, 5, 1],
    })


class EventBarTests(unittest.TestCase):
    def test_volume_closes_on_equality_and_keeps_oversized_observation_whole(self):
        source = prepare_source(candles().iloc[::-1])
        bars = build_bars(source, "volume", 10)
        self.assertEqual(bars.source_rows.tolist(), [2, 1])
        self.assertEqual(bars.volume.tolist(), [10, 25])
        self.assertEqual(bars.dollar_volume.tolist(), [1012, 2600])
        self.assertEqual(bars.trade_count.tolist(), [5, 10])
        self.assertEqual(bars.iloc[0][["open", "high", "low", "close"]].tolist(), [100, 104, 99, 103])
        self.assertEqual(bars.start_date.tolist(), source.date.iloc[[0, 2]].tolist())
        self.assertEqual(bars.date.tolist(), source.date.iloc[[1, 2]].tolist())

    def test_appending_input_preserves_closed_bars(self):
        source = prepare_source(candles())
        for kind, threshold in [("volume", 10), ("dollar", 1000), ("range", 4), ("tick", 5)]:
            with self.subTest(kind=kind):
                partial = build_bars(source.iloc[:2], kind, threshold)
                full = build_bars(source, kind, threshold)
                pd.testing.assert_frame_equal(partial, full.iloc[:len(partial)])
                empty = build_bars(source, kind, 1_000_000)
                self.assertTrue(empty.empty)
                self.assertEqual(empty.columns.tolist(), full.columns.tolist())

    def test_range_uses_running_extremes_relative_to_the_open(self):
        data = candles().drop(columns=["volume", "trade_count", "vwap"])
        bars = build_bars(prepare_source(data), "range", 5)
        self.assertEqual(bars.source_rows.tolist(), [2, 2, 1])
        self.assertEqual(bars.high.tolist(), [104, 106, 103])
        self.assertEqual(bars.low.tolist(), [99, 100, 98])
        self.assertNotIn("volume", bars)

    def test_trades_preserve_ties_and_exact_turnover(self):
        source = prepare_source(trades(), "xyz")
        bars = build_bars(source, "dollar", 32)
        self.assertEqual(bars.dollar_volume.tolist(), [32, 60])
        self.assertEqual(bars.close.tolist(), [11, 12])
        self.assertEqual(bars.volume.tolist(), [3, 5])
        self.assertEqual(bars.trade_count.tolist(), [2, 1])
        ticks = build_bars(source, "tick", 2)
        self.assertEqual(ticks.open.tolist(), [10, 12])
        self.assertEqual(ticks.close.tolist(), [11, 8])

    def test_fractional_trade_sizes_and_reported_turnover(self):
        raw = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=10, freq="s"),
                            "price": 1, "size": 0.1})
        self.assertEqual(build_bars(prepare_source(raw, "XYZ"), "volume", 1).source_rows.tolist(), [10])
        source = prepare_source(candles().assign(dollar_volume=[400, 600, 2500, 300, 200]))
        bars = build_bars(source, "dollar", 1000)
        self.assertEqual(bars.dollar_volume.tolist(), [1000, 2500])

    def test_time_bars_use_closed_clock_minutes_for_trades(self):
        source = prepare_source(trades(), "XYZ")
        bars = build_bars(source)
        self.assertEqual(bars.source_rows.tolist(), [3])
        self.assertEqual(bars.date.iloc[0], pd.Timestamp("2024-06-03T13:31:00Z"))
        self.assertEqual(bars.volume.tolist(), [8])
        self.assertTrue(build_bars(source.iloc[:1]).empty)

    def test_candle_time_bars_and_ticker_selection(self):
        data = pd.concat([candles().assign(ticker="AB"), candles()]).rename(columns=str.title)
        with self.assertRaisesRegex(ValueError, "Select one ticker"):
            prepare_source(data)
        bars = build_bars(prepare_source(data, "xyz"))
        self.assertEqual(bars.ticker.unique().tolist(), ["XYZ"])
        self.assertEqual(bars.close.tolist(), candles().close.tolist())
        self.assertEqual(bars.source_rows.tolist(), [1] * 5)
        self.assertTrue(bars.date.equals(bars.start_date))

    def test_missing_activity_and_bad_thresholds(self):
        source = prepare_source(candles().drop(columns=["volume", "vwap", "trade_count"]))
        for kind in ("volume", "dollar", "tick"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "require"):
                build_bars(source, kind, 5)
        with self.assertRaisesRegex(ValueError, "dollar_volume"):
            build_bars(prepare_source(candles().drop(columns="vwap")), "dollar", 10)
        for threshold in (None, 0, -1, np.nan, np.inf):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "positive"):
                build_bars(source, "range", threshold)
        with self.assertRaisesRegex(ValueError, "whole"):
            build_bars(source, "tick", 0.5)
        with self.assertRaisesRegex(ValueError, "Time bars"):
            build_bars(source, "time", 10)

    def test_invalid_source_rows(self):
        for col, bad in [("volume", -1), ("volume", np.nan), ("high", 1),
                         ("low", np.inf), ("trade_count", 2.5), ("open", 0)]:
            with self.subTest(col=col, value=bad), self.assertRaises(ValueError):
                prepare_source(candles().assign(**{col: bad}))
        with self.assertRaisesRegex(ValueError, "unique"):
            prepare_source(pd.concat([candles(), candles()]))
        with self.assertRaisesRegex(ValueError, "timestamp"):
            prepare_source(candles().assign(date=pd.NaT))

    def test_quiet_and_busy_activity_uses_source_clock_bars(self):
        bars = build_bars(prepare_source(candles()))
        summary = activity_summary(bars)
        self.assertEqual(summary.bars.tolist(), [3, 2])
        self.assertAlmostEqual(summary.loc["quiet", "volume_share"], 9 / 40)
        moves = np.abs(np.log(bars.close / bars.open))
        self.assertAlmostEqual(summary.loc["busy", "movement_share"], moves.iloc[[1, 2]].sum() / moves.sum())
        zero = activity_summary(bars.assign(volume=0, close=bars.open))
        self.assertEqual(zero.bars.tolist(), [5, 0])
        self.assertTrue(zero[["volume_share", "movement_share"]].isna().all().all())
        with self.assertRaisesRegex(ValueError, "volume"):
            activity_summary(bars.drop(columns="volume"))
