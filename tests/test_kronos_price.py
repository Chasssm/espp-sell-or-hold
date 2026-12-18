"""Lightweight checks for aligned terminal forecasts and shared scores."""

import unittest

import numpy as np
import pandas as pd
import torch

from scripts.kronos_price import KronosPrice, terminal_prices
from scripts.walk_forward_price import score, summarize


class SampleMeanPredictor:
    """Stand in for upstream predict_batch, which returns path means."""

    def __init__(self, model, tokenizer, **settings):
        pass

    def predict_batch(self, history, dates, future, *, pred_len, sample_count, **settings):
        return [
            pd.DataFrame({"close": (torch.rand(sample_count, pred_len) + 100).mean(0).numpy()},
                         index=pd.DatetimeIndex(sessions))
            for sessions in future
        ]


class KronosPriceTests(unittest.TestCase):
    def test_terminal_price_uses_twentieth_close_and_checks_date(self):
        dates = pd.bdate_range("2024-01-02", periods=20)
        rows = pd.DataFrame({"label_end": [dates[-1]]})
        forecast = pd.DataFrame({"close": np.arange(100, 120)}, index=dates)
        np.testing.assert_array_equal(terminal_prices([forecast], rows, 20), [119])
        with self.assertRaisesRegex(ValueError, "align"):
            terminal_prices([forecast.iloc[:-1]], rows, 20)

    def test_adapter_preserves_sample_mean_and_seed(self):
        dates = pd.bdate_range("2024-01-02", periods=80)
        bars = pd.DataFrame(100.0, index=dates, columns=["open", "high", "low", "close", "volume"])
        rows = pd.DataFrame({
            "decision_time": [dates[59]], "execution_date": [dates[60]], "label_end": [dates[-1]],
        })
        adapter = KronosPrice.__new__(KronosPrice)
        adapter.device, adapter.tokenizer = "cpu", None
        adapter.predictor_type = SampleMeanPredictor
        adapter.settings = dict(max_context=2048, clip=5, batch_size=8, sample_count=5,
                                temperature=1.0, top_k=0, top_p=0.9)
        model = torch.nn.Identity()
        actual = adapter.forecast(model, bars, rows, 60, 20, 42)
        np.testing.assert_array_equal(actual, adapter.forecast(model, bars, rows, 60, 20, 42))
        torch.manual_seed(42)
        expected = (torch.rand(5, 20) + 100).mean(0)[-1].item()
        np.testing.assert_array_equal(actual, [expected])
        shifted = rows.assign(execution_date=dates[61])
        with self.assertRaisesRegex(ValueError, "calendar"):
            adapter.forecast(model, bars, shifted, 60, 20, 42)

    def test_fine_tune_rejects_targets_at_inner_boundary(self):
        adapter = KronosPrice.__new__(KronosPrice)
        adapter.device = "cpu"
        adapter.training = {"batch_size": 16}
        adapter.settings = {"clip": 5}
        adapter.tokenizer = torch.nn.Identity()
        adapter.time_stamps = None
        train = pd.DataFrame({"label_end": pd.to_datetime(["2024-07-01"])})
        inner = pd.DataFrame({"decision_time": pd.to_datetime(["2024-07-02"]),
                              "label_end": pd.to_datetime(["2024-08-01"])})
        with self.assertRaisesRegex(ValueError, "boundary"):
            adapter.fit(None, None, train, inner,
                        {"validation_start": "2024-07-01", "test_start": "2025-01-01"},
                        None, 42, 60, 20)

    def test_shared_score_and_summary_include_rmse(self):
        rows = pd.DataFrame({"target_price": [110, 90], "decision_close": [100, 100],
                             "label": [1, 0], "excess_return": [0.1, -0.1]})
        metrics = score(rows, np.array([105, 95]), margin=0)
        self.assertEqual(metrics["price_rmse"], 5.0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["mean_excess_return"], 0.05)
        summary, _ = summarize(pd.DataFrame([dict(variant="current", model="kronos",
                                                    fold="2025", **metrics)]), {})
        self.assertEqual(summary.price_rmse.item(), 5.0)

    def test_runner_uses_same_scoring_rows_for_local_and_kronos(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch

        from scripts.walk_forward_price import run

        dates = pd.bdate_range("2025-01-02", periods=50)
        rows = pd.DataFrame({
            "ticker": ["MRVL"] * 2, "decision_time": dates[:2],
            "label_end": dates[20:22], "decision_close": [100.0, 100.0],
            "target_price": [110.0, 90.0], "label": [1, 0], "excess_return": [0.1, -0.1],
        })
        splits = {name: (np.ones((2, 60, 1)), rows.copy())
                  for name in ("train", "validation", "test")}
        config = {
            "data": {"tickers": {"targets": ["MRVL"]}, "snapshot_sha256": {"MRVL": "mock"}},
            "split": {"train_start": "2020-01-01"},
            "features": {"lookback_sessions": 60}, "labels": {"horizon_sessions": 20},
            "evaluation": {"price_margin": 0},
        }
        plan = {
            "base_config": "configs/experiment_price.yaml", "device": "cpu",
            "models": ["random_walk", "kronos_mini_zero_shot"], "seeds": [42],
            "folds": [["outer", "2025-01-01", "2025-04-01"]], "inner_validation_months": 6,
            "kronos": {"training_seeds": [42], "inference_seeds": [42],
                       "reported_cutoff_exclusive": "2024-07-01"},
        }
        kronos = Mock(settings={}, training={}, hashes={})
        kronos.forecast.return_value = np.array([105., 95.])
        prepared = {"current": (config, {"outer": splits})}
        with TemporaryDirectory() as directory, patch(
            "scripts.walk_forward_price.prepare_variants",
            return_value=(prepared, {}, {"current": {"MRVL": None}}),
        ), patch("scripts.walk_forward_price.KronosPrice", return_value=kronos):
            output = Path(directory)
            metrics = run(plan, output)
            predictions = pd.read_csv(output / "predictions.csv")
        keys = ["ticker", "decision_time", "label_end", "target_price"]
        local, pretrained = (group[keys].reset_index(drop=True)
                             for _, group in predictions.groupby("model"))
        pd.testing.assert_frame_equal(local, pretrained)
        self.assertEqual(set(metrics.pretraining_period), {"post_reported_cutoff"})
        self.assertEqual(metrics.loc[metrics.model.str.startswith("kronos"), "price_rmse"].item(), 5)
