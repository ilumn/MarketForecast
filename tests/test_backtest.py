import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

from prototype.marketforecast.backtest import backtest, make_samples, score, walk_forward
from prototype.marketforecast.bars import build_bars, prepare_source
from prototype.marketforecast.cli import write_csv


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "prototype" / "main.py"


def history():
    dates = pd.bdate_range("2024-01-01", periods=140)
    close = 100 + np.arange(len(dates)) / 10 + np.sin(np.arange(len(dates)))
    return pd.DataFrame({"ticker": "XYZ", "date": dates, "open": close, "high": close + 1,
                         "low": close - 1, "close": close, "volume": np.arange(1, 141)})


class BacktestTests(unittest.TestCase):
    def test_labels_follow_actual_bar_closes_and_features_only_use_the_past(self):
        bars = build_bars(prepare_source(history()), "volume", 75)
        features, labels = make_samples(bars, 3)
        i = labels.index[0]
        self.assertEqual(labels.loc[i, "origin_date"], bars.loc[i, "date"])
        self.assertEqual(labels.loc[i, "target_date"], bars.loc[i + 3, "date"])
        self.assertEqual(labels.loc[i, "actual_close"], bars.loc[i + 3, "close"])
        cutoff = i + 10
        truncated, _ = make_samples(bars.iloc[:cutoff + 4], 3)
        pd.testing.assert_frame_equal(features.loc[:cutoff], truncated)

    def test_walk_forward_purges_overlapping_labels_and_keeps_tied_dates_together(self):
        bars = build_bars(prepare_source(history()))
        bars.loc[::2, "date"] = bars.date.shift(-1).loc[::2]
        _, labels = make_samples(bars, 4)
        splits = list(walk_forward(labels, 0.35, 3))
        used = []
        for train, test in splits:
            self.assertLess(labels.loc[train, "target_date"].max(), labels.loc[test, "origin_date"].min())
            used.extend(labels.index[test])
            test_dates = labels.loc[test, "origin_date"]
            self.assertTrue(test.equals(labels.origin_date.isin(test_dates)))
        self.assertEqual(used, labels.index[labels.index >= used[0]].tolist())
        self.assertLess(splits[0][0].sum(), splits[-1][0].sum())

    def test_prediction_export_and_training_majority_match_each_fold(self):
        bars = build_bars(prepare_source(history()))
        _, labels = make_samples(bars, 2)
        output = backtest(bars, horizon=2, test_fraction=0.25, folds=2)
        for fold, (train, test) in enumerate(walk_forward(labels, 0.25, 2), start=1):
            rows = output.loc[output.fold == fold]
            expected = np.sign(labels.loc[train, "target_return"]).mode().iat[0]
            self.assertTrue(rows.majority_direction.eq(expected).all())
            self.assertEqual(rows.target_date.tolist(), labels.loc[test, "target_date"].tolist())
        self.assertTrue(np.isfinite(output[["xgboost_close", "tree_close"]]).all().all())
        scores = score(output)
        self.assertAlmostEqual(scores.loc["Last close", "MAE"], (output.last_close - output.actual_close).abs().mean())
        direction = np.sign(output.actual_close - output.last_close)
        self.assertAlmostEqual(scores.loc["Training majority", "direction_accuracy"],
                               (output.majority_direction == direction).mean())

    def test_short_series_and_invalid_splits(self):
        bars = build_bars(prepare_source(history()))
        for horizon, fraction, folds in [(0, 0.2, 1), (140, 0.2, 1), (1, 1, 1),
                                         (1, 0.2, 100), (1, 0.2, 0), (90, 0.5, 1)]:
            with self.subTest(horizon=horizon, fraction=fraction, folds=folds), self.assertRaises(ValueError):
                backtest(bars, horizon, fraction, folds)

    def test_failed_export_preserves_previous_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bars.csv"
            path.write_text("previous export")
            with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    write_csv(history(), path)
            self.assertEqual(path.read_text(), "previous export")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_cli_bars_and_backtest_from_outside_the_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            history().rename(columns=str.title).to_csv(path / "input.csv", index=False)
            common = ["--input", "input.csv", "--ticker", "XYZ", "--bar-type", "volume", "--threshold", "75"]
            export = subprocess.run([sys.executable, str(SCRIPT), "bars", *common, "--activity", "--output", "bars.csv"],
                                    cwd=tmp, capture_output=True, text=True, check=True)
            self.assertIn("movement_share", export.stdout)
            self.assertGreater(len(pd.read_csv(path / "bars.csv")), 30)
            result = subprocess.run([sys.executable, str(SCRIPT), "backtest", *common, "--predictions", "test.csv"],
                                    cwd=tmp, capture_output=True, text=True, check=True)
            self.assertIn("Last close", result.stdout)
            self.assertGreater(len(pd.read_csv(path / "test.csv")), 0)
            fail = subprocess.run([sys.executable, str(SCRIPT), "bars", *common, "--output", "input.csv"],
                                  cwd=tmp, capture_output=True, text=True)
            self.assertEqual(fail.returncode, 2)
            self.assertIn("different from the input", fail.stderr)
