"""Offline coverage for market validation and exact-request caching."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.data.market import load_daily_bars, validate_bars


def sample():
    return pd.DataFrame({
        "Open": [10, 11, 12], "High": [11, 12, 13], "Low": [9, 10, 11],
        "Close": [10, 11, 12], "Adj Close": [9, 10, 12], "Volume": [100, 0, 100],
        "Dividends": [0, 0, 1], "Stock Splits": [0, 2, 0],
    }, index=pd.date_range("2024-01-02", periods=3, tz="America/New_York"))


class MarketDataTests(unittest.TestCase):
    def test_cache_validates_roundtrip_and_preserves_actions(self):
        calls = []

        def fetch(ticker, start, end):
            calls.append((ticker, start, end))
            return sample()

        with TemporaryDirectory() as directory:
            args = ("mrvl", "2024-01-01", "2024-02-01", Path(directory))
            first = load_daily_bars(*args, fetch=fetch)
            second = load_daily_bars(*args, fetch=fetch)
            pd.testing.assert_frame_equal(first, second, check_dtype=False)
            self.assertEqual(first.stock_splits.tolist(), [0, 2, 0])
            self.assertEqual(first.dividends.tolist(), [0, 0, 1])
            self.assertEqual(first.index[0], pd.Timestamp("2024-01-02"))
            load_daily_bars(*args, refresh=True, fetch=fetch)
        self.assertEqual(calls, [("MRVL", "2024-01-01", "2024-02-01")] * 2)

    def test_identical_duplicates_are_collapsed_and_conflicts_rejected(self):
        original = sample()
        identical = pd.concat([original, original.iloc[:1]])
        self.assertEqual(len(validate_bars(identical)), 3)
        conflict = original.iloc[:1].assign(Volume=999)
        with self.assertRaisesRegex(ValueError, "Conflicting bars"):
            validate_bars(pd.concat([original, conflict]))

    def test_partial_bars_remain_missing_and_impossible_bars_raise(self):
        original = sample().assign(Volume=[100.0, float("nan"), 100.0])
        result = validate_bars(original)
        self.assertTrue(pd.isna(result.close.iloc[1]))
        with self.assertRaisesRegex(ValueError, "Inconsistent OHLC"):
            validate_bars(sample().assign(High=1))
