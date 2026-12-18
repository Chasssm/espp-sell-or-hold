"""Tests for price labels, the price-target transform, baselines, metrics and regression training."""

import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.evaluation.price import price_actions, price_metrics
from src.features.interfaces import build_labels
from src.features.targets import PriceTarget
from src.models.neural import LSTM, MLP
from src.models.price import DriftPrice, RandomWalkPrice, select_ridge
from src.training.neural import fit_classifier


class PriceLabelTests(unittest.TestCase):
    def test_target_is_the_close_at_label_end(self):
        dates = pd.date_range("2024-01-02", periods=5, freq="B")
        bars = pd.DataFrame({
            "open": [99, 10, 10, 10, 10], "close": [99, 10, 12, 9, 10],
            "dividends": 0.0, "stock_splits": 0.0,
        }, index=dates)
        labels = build_labels(bars, {"horizon_sessions": 2, "threshold": 0})
        self.assertEqual(labels.decision_close.tolist(), [99, 10, 12])
        self.assertEqual(labels.target_price.tolist(), [12, 9, 10])
        for decision, row in labels.iterrows():
            self.assertEqual(row.target_price, bars.close[row.label_end])


class PriceTargetTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({"decision_close": [10.0, 20.0, 40.0], "target_price": [11.0, 18.0, 48.0]})

    def test_round_trip_returns_dollar_prices(self):
        target = PriceTarget().fit(self.rows)
        standardized = target.transform(self.rows)
        self.assertAlmostEqual(standardized.mean(), 0.0)
        np.testing.assert_allclose(target.to_price(standardized, self.rows.decision_close), self.rows.target_price)

    def test_scale_is_fitted_on_the_given_rows_only(self):
        target = PriceTarget().fit(self.rows.iloc[:2])
        expected = np.log([1.1, 0.9])
        self.assertAlmostEqual(target.mean_, expected.mean())
        self.assertAlmostEqual(target.scale_, expected.std())

    def test_rejects_non_positive_prices_and_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            PriceTarget().fit(self.rows.assign(target_price=[0.0, 1.0, 2.0]))
        target = PriceTarget().fit(self.rows)
        with self.assertRaises(ValueError):
            target.to_price(np.zeros(2), self.rows.decision_close)

    def test_baselines(self):
        target = PriceTarget().fit(self.rows)
        windows = np.zeros((3, 4, 2))
        walk = target.to_price(RandomWalkPrice(target).predict_outputs(windows), self.rows.decision_close)
        np.testing.assert_allclose(walk, self.rows.decision_close)
        drift = target.to_price(DriftPrice().predict_outputs(windows), self.rows.decision_close)
        np.testing.assert_allclose(drift, self.rows.decision_close * np.exp(target.mean_))


class PriceMetricTests(unittest.TestCase):
    def test_actions_compare_the_forecast_with_the_decision_close(self):
        close = pd.Series([10.0, 10.0, 10.0])
        self.assertEqual(price_actions(np.array([10.5, 10.0, 9.0]), close, 0.0).tolist(), [1, 0, 0])
        self.assertEqual(price_actions(np.array([10.5, 10.0, 9.0]), close, 0.1).tolist(), [0, 0, 0])
        with self.assertRaises(ValueError):
            price_actions(np.array([1.0, 1.0, 1.0]), close, -0.1)

    def test_errors_direction_and_returns(self):
        rows = pd.DataFrame({
            "decision_close": [10.0, 10.0, 10.0, 10.0], "target_price": [12.0, 8.0, 11.0, 9.0],
            "label": [1, 0, 1, 0], "excess_return": [0.2, -0.2, 0.1, -0.1],
        })
        metrics = price_metrics(rows, np.array([11.0, 9.0, 9.0, 11.0]), 0.0)
        self.assertAlmostEqual(metrics["price_mae"], 1.5)
        self.assertAlmostEqual(metrics["price_rmse"], np.sqrt((1 + 1 + 4 + 4) / 4))
        self.assertAlmostEqual(metrics["direction_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["hold_rate"], 0.5)
        self.assertAlmostEqual(metrics["mean_excess_return"], (0.2 - 0.1) / 4)
        self.assertAlmostEqual(metrics["roc_auc"], 0.5)


class PriceModelTests(unittest.TestCase):
    def test_ridge_selects_the_penalty_with_lowest_validation_error(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(80, 3, 2))
        y = x.reshape(80, -1) @ np.array([1.0, 0, 0, 0, 0, -1.0])
        model, alpha = select_ridge(x[:60], y[:60], x[60:], y[60:], [1e4, 0.01])
        self.assertEqual(alpha, 0.01)
        self.assertLess(np.mean((model.predict_outputs(x[60:]) - y[60:]) ** 2), 0.01)

    def test_regression_training_fits_unbounded_targets(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(64, 4, 2)).astype(np.float32)
        y = (3 * x[:, -1, 0]).astype(np.float32)
        model = MLP(4, 2)
        history, _ = fit_classifier(
            model, (x, y), (x, y),
            {"batch_size": 16, "learning_rate": 0.01, "max_epochs": 60, "patience": 60},
            torch.device("cpu"), 0, nn.MSELoss(),
        )
        self.assertLess(history[-1]["validation_loss"], 0.1 * history[0]["validation_loss"])
        self.assertGreater(np.abs(model.predict_outputs(x)).max(), 1.0)  # Not squashed by a sigmoid.

    def test_gradient_clipping_caps_the_norm_seen_by_the_optimizer(self):
        from unittest import mock

        x = np.ones((4, 3, 2), dtype=np.float32)
        y = np.full(4, 1000.0, dtype=np.float32)  # Huge error, so the raw gradient is huge.
        norms = {}
        original_step = torch.optim.Adam.step
        for clip in (None, 0.5):
            seen = []

            def recording_step(optimizer, *args, **kwargs):
                grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
                seen.append(float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))))
                return original_step(optimizer, *args, **kwargs)

            torch.manual_seed(0)
            with mock.patch.object(torch.optim.Adam, "step", recording_step):
                fit_classifier(MLP(3, 2), (x, y), (x, y),
                               {"batch_size": 4, "learning_rate": 0.001, "max_epochs": 3, "patience": 3,
                                "gradient_clip": clip}, torch.device("cpu"), 0, nn.MSELoss())
            norms[clip] = max(seen)
        self.assertGreater(norms[None], 0.5)
        self.assertLessEqual(norms[0.5], 0.5 + 1e-4)


class LSTMTests(unittest.TestCase):
    def test_one_output_per_window_and_gradients_reach_every_weight(self):
        model = LSTM(5, hidden_size=32)
        outputs = model(torch.randn(3, 60, 5))
        self.assertEqual(outputs.shape, (3,))
        outputs.sum().backward()
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_parameter_count(self):
        # Four gates, each with input and recurrent weights and two biases, plus the output layer.
        model = LSTM(5, hidden_size=32)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4 * (5 * 32 + 32 * 32 + 2 * 32) + 33)

    def test_output_depends_on_session_order(self):
        torch.manual_seed(0)
        model = LSTM(5, hidden_size=8)
        windows = torch.randn(2, 10, 5)
        self.assertFalse(torch.allclose(model(windows), model(windows.flip(1))))

    def test_rejects_invalid_settings(self):
        with self.assertRaises(ValueError):
            LSTM(5, hidden_size=0)
        with self.assertRaises(ValueError):
            LSTM(5, hidden_size=8, dropout=1.0)


if __name__ == "__main__":
    unittest.main()
