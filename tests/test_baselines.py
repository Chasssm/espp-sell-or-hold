"""Tests for terminal wealth, baseline scores, and validation metrics."""

import unittest

import numpy as np
import pandas as pd

from src.evaluation.interfaces import classification_metrics
from src.features.interfaces import build_labels
from src.models.baselines import ConstantDecision, select_logistic


class TerminalLabelTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2024-01-02", periods=5, freq="B")
        self.bars = pd.DataFrame({
            "open": [99, 10, 10, 10, 10],
            "close": [99, 10, 12, 9, 10],
            "dividends": 0.0,
            "stock_splits": 0.0,
        }, index=self.dates)
        self.config = {"horizon_sessions": 2, "threshold": 0}

    def test_signal_timing_positive_negative_tie_and_incomplete_horizon(self):
        labels = build_labels(self.bars, self.config)
        self.assertEqual(labels.index.tolist(), list(self.dates[:3]))
        self.assertEqual(labels.execution_date.tolist(), list(self.dates[1:4]))
        self.assertEqual(labels.label_end.tolist(), list(self.dates[2:]))
        np.testing.assert_allclose(labels.excess_return, [0.2, -0.1, 0])
        self.assertEqual(labels.label.tolist(), [1, 0, 0])
        self.assertEqual(build_labels(self.bars, self.config | {"threshold": 0.2}).label.tolist(), [0, 0, 0])

    def test_split_normalized_prices_and_dividend_entitlements(self):
        self.bars.loc[self.dates[1], "dividends"] = 1
        self.bars.loc[self.dates[2], ["dividends", "stock_splits"]] = [2, 4]
        first = build_labels(self.bars, self.config).iloc[0]
        self.assertEqual(first.sell_wealth, 11)
        self.assertEqual(first.hold_wealth, 15)
        self.assertAlmostEqual(first.excess_return, 15 / 11 - 1)

    def test_missing_action_data_invalidates_crossing_windows(self):
        self.bars.loc[self.dates[1], "dividends"] = np.nan
        self.assertEqual(build_labels(self.bars, self.config).index.tolist(), [self.dates[2]])


class BaselineTests(unittest.TestCase):
    def test_constant_scores_metrics_and_single_class_auc(self):
        x = np.zeros((4, 2, 2))
        labels = pd.Series([0, 0, 1, 1])
        sell = pd.Series(ConstantDecision(False).predict_scores(x))
        hold = pd.Series(ConstantDecision(True).predict_scores(x))
        self.assertEqual(classification_metrics(labels, sell, 0.5)["roc_auc"], 0.5)
        self.assertEqual(classification_metrics(labels, sell, 0.5)["precision"], 0.0)
        self.assertEqual(classification_metrics(labels, hold, 0.5)["recall"], 1.0)
        self.assertIsNone(classification_metrics(pd.Series([1] * 4), hold, 0.5)["roc_auc"])

    def test_logistic_preserves_sample_order(self):
        x = np.array([-2, -1, 1, 2]).reshape(4, 1, 1)
        y = np.array([0, 0, 1, 1])
        model, c = select_logistic(x, y, x, y, [0.1, 1.0], 42)
        self.assertEqual(c, 0.1)
        np.testing.assert_array_equal(model.predict_scores(x) >= 0.5, y)
