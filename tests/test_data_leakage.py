"""Offline tests for causal inputs, purging, and cross-stock isolation."""

import unittest

import numpy as np
import pandas as pd

from src.data.market import align_sessions
from src.data.splits import split_examples
from src.features.interfaces import prepare_splits
from src.features.windows import build_features, build_windows


def bars(count=40, start="2024-01-01"):
    dates = pd.bdate_range(start, periods=count)
    close = np.linspace(20, 50, count)
    return pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "adj_close": close, "volume": 100,
    }, index=dates)


FEATURES = {"names": ["return_1d", "intraday_range"], "lookback_sessions": 3, "rolling_sessions": 3}
CONFIG = {
    "features": FEATURES,
    "labels": {"horizon_sessions": 2},
    "split": {
        "train_start": "2024-01-01", "validation_start": "2024-01-15",
        "test_start": "2024-01-29", "test_end": "2024-02-26",
    },
}


class DataLeakageTests(unittest.TestCase):
    def test_future_prices_do_not_change_earlier_features_or_inputs(self):
        original = bars()
        changed = original.copy()
        cutoff = original.index[12]
        changed.loc[changed.index > cutoff, ["open", "high", "low", "close", "adj_close"]] *= 3
        pd.testing.assert_frame_equal(build_features(original, FEATURES).loc[:cutoff], build_features(changed, FEATURES).loc[:cutoff])
        a, a_meta = build_windows("MRVL", original, FEATURES, 2)
        b, b_meta = build_windows("MRVL", changed, FEATURES, 2)
        np.testing.assert_array_equal(a[a_meta.decision_time <= cutoff], b[b_meta.decision_time <= cutoff])

    def test_split_purges_boundary_and_missing_endpoints(self):
        rows = pd.DataFrame({
            "decision_time": pd.to_datetime(["2024-01-10", "2024-01-11", "2024-01-15", "2024-01-26", "2024-02-01", "2024-02-22"]),
            "label_end": pd.to_datetime(["2024-01-12", "2024-01-15", "2024-01-17", "2024-01-29", None, "2024-02-26"]),
        })
        train, validation, test = split_examples(rows, CONFIG["split"])
        self.assertEqual(train.index.tolist(), [0])
        self.assertEqual(validation.index.tolist(), [2])
        self.assertTrue(test.empty)

    def test_scaler_uses_only_purged_training_features(self):
        original = bars()
        changed = original.copy()
        changed.loc["2024-01-15":, "adj_close"] *= 10
        original_splits, original_scaler = prepare_splits({"MRVL": original}, CONFIG)
        changed_splits, changed_scaler = prepare_splits({"MRVL": changed}, CONFIG)
        np.testing.assert_array_equal(original_scaler.mean_, changed_scaler.mean_)
        np.testing.assert_array_equal(original_scaler.scale_, changed_scaler.scale_)
        train, _ = original_splits["train"]
        np.testing.assert_allclose(train.mean(axis=(0, 1)), 0, atol=1e-12)
        self.assertFalse(np.array_equal(original_splits["validation"][0], changed_splits["validation"][0]))

    def test_held_out_ticker_contributes_only_to_test(self):
        splits, scaler = prepare_splits(
            {"MRVL": bars(), "GEV": bars() * 5}, CONFIG,
            train_tickers={"MRVL"}, evaluation_tickers={"GEV"},
        )
        self.assertEqual(set(splits["train"][1].ticker), {"MRVL"})
        self.assertEqual(set(splits["validation"][1].ticker), {"MRVL"})
        self.assertEqual(set(splits["test"][1].ticker), {"GEV"})
        _, training_only_scaler = prepare_splits({"MRVL": bars()}, CONFIG)
        np.testing.assert_array_equal(scaler.mean_, training_only_scaler.mean_)

    def test_missing_sessions_invalidate_windows_without_prelisting_fill(self):
        full = bars()
        late = full.iloc[5:].drop(full.index[12])
        panel = align_sessions({"MRVL": full, "GEV": late})
        self.assertEqual(panel["GEV"].index[0], full.index[5])
        self.assertTrue(panel["GEV"].loc[full.index[12]].isna().all())
        _, rows = build_windows("GEV", panel["GEV"], FEATURES, 2)
        self.assertFalse(rows.decision_time.isin(full.index[10:15]).any())

    def test_relative_volume_is_causal_opt_in_and_drops_zero_volume(self):
        original = bars()
        original["volume"] = np.arange(100, 140)
        volume_features = {**FEATURES, "names": [*FEATURES["names"], "relative_volume"]}
        self.assertNotIn("relative_volume", build_features(original, FEATURES).columns)
        changed = original.copy()
        cutoff = original.index[12]
        changed.loc[changed.index > cutoff, "volume"] *= 7
        pd.testing.assert_frame_equal(
            build_features(original, volume_features).loc[:cutoff],
            build_features(changed, volume_features).loc[:cutoff],
        )
        zero = original.copy()
        zero.loc[zero.index[20], "volume"] = 0
        _, rows = build_windows("MRVL", zero, volume_features, 2)
        self.assertFalse(rows.decision_time.isin(zero.index[20:23]).any())
