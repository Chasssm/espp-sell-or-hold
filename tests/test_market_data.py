"""Offline coverage for market validation and exact-request caching."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import yaml

from src.data.interfaces import load_ohlcv, snapshot_paths
from src.data.market import load_daily_bars, snapshot_sha256, validate_bars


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

    def test_snapshot_digest_is_recorded_and_enforced(self):
        def fetch(ticker, start, end):
            return sample()

        with TemporaryDirectory() as directory:
            args = ("MRVL", "2024-01-01", "2024-02-01", Path(directory))
            load_daily_bars(*args, fetch=fetch)
            cache = Path(directory) / "v1_MRVL_2024-01-01_2024-02-01.csv"
            digest = snapshot_sha256(cache)
            self.assertNotIn(b"\r\n", cache.read_bytes())
            record = json.loads(cache.with_suffix(".provenance.json").read_text(encoding="utf-8"))
            self.assertEqual((record["sha256"], record["rows"], record["source"]), (digest, 3, "fetch"))
            load_daily_bars(*args, expected_sha256=digest.upper(), fetch=fetch)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_daily_bars(*args, expected_sha256="0" * 64, fetch=fetch)

    def test_download_with_unexpected_digest_does_not_replace_cache(self):
        def fetch(ticker, start, end):
            return sample()

        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_daily_bars("MRVL", "2024-01-01", "2024-02-01", Path(directory),
                                expected_sha256="0" * 64, fetch=fetch)
            self.assertEqual(list(Path(directory).iterdir()), [])


    def test_unquoted_yaml_ticker_is_rejected_with_a_clear_error(self):
        config = yaml.safe_load("tickers: {targets: [MRVL], peers: [ON]}\ncache_dir: data/raw\n"
                                "start_date: '2019-06-01'\nend_date: '2026-12-01'\n")
        self.assertIs(config["tickers"]["peers"][0], True)
        with self.assertRaisesRegex(ValueError, "quote them"):
            snapshot_paths(config)
        with self.assertRaisesRegex(ValueError, "quote them"):
            load_ohlcv({**config, "source": "yfinance", "interval": "1d"})


class ContextSeriesTests(unittest.TestCase):
    def test_context_is_joined_causally_and_never_becomes_a_ticker(self):
        vix = sample().drop(index=sample().index[1])  # the context series lacks one session
        vix[["Open", "High", "Low", "Close", "Adj Close"]] = [[20] * 5, [30] * 5]
        with TemporaryDirectory() as directory:
            load_daily_bars("MRVL", "2024-01-01", "2024-02-01", Path(directory), fetch=lambda *a: sample())
            load_daily_bars("^VIX", "2024-01-01", "2024-02-01", Path(directory), fetch=lambda *a: vix)
            config = {
                "source": "yfinance", "interval": "1d", "start_date": "2024-01-01",
                "end_date": "2024-02-01", "cache_dir": directory,
                "tickers": {"targets": ["MRVL"]}, "context": {"vix": "^VIX"},
                "snapshot_sha256": {"^VIX": snapshot_sha256(Path(directory) / "v1_^VIX_2024-01-01_2024-02-01.csv")},
            }
            histories = load_ohlcv(config)
            self.assertEqual(list(histories), ["MRVL"])
            # The missing middle session takes the earlier close (20), never the later one (30).
            self.assertEqual(histories["MRVL"].vix_close.tolist(), [20, 20, 30])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_ohlcv({**config, "snapshot_sha256": {"^VIX": "0" * 64}})
            with self.assertRaisesRegex(ValueError, "context series"):
                load_ohlcv({**config, "context": {"vix": "MRVL"}})
