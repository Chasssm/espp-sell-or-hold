"""Offline tests for forecast alignment, causal inputs, and scoring."""

import unittest

import numpy as np
import pandas as pd

from src.evaluation.interfaces import decision_metrics
from src.models.kronos import forecast_inputs, predicted_excess_return


class KronosTests(unittest.TestCase):
    def test_future_price_edits_do_not_change_forecast_inputs(self):
        dates = pd.bdate_range("2025-01-02", periods=81)
        bars = pd.DataFrame(
            np.full((81, 5), 10.0), index=dates,
            columns=["open", "high", "low", "close", "volume"],
        )
        decision = dates[59]
        changed = bars.copy()
        changed.loc[dates[60]:] *= 100
        past, past_dates, future = forecast_inputs(bars, decision, 60, 20)
        edited, edited_past_dates, edited_future = forecast_inputs(changed, decision, 60, 20)
        pd.testing.assert_frame_equal(past, edited)
        pd.testing.assert_series_equal(past_dates, edited_past_dates)
        pd.testing.assert_series_equal(future, edited_future)
        self.assertEqual(past.index[-1], decision)
        self.assertEqual(future.tolist(), dates[60:80].tolist())

    def test_score_uses_first_open_final_close_and_auc_uses_raw_scores(self):
        forecast = pd.DataFrame({"open": [10, 200], "close": [120, 11]})
        self.assertAlmostEqual(predicted_excess_return(forecast), 0.1)
        self.assertEqual(predicted_excess_return(forecast.assign(close=[15, 10])), 0.0)
        scores = pd.Series([-0.3, -0.1, 0.01, 0.02])
        labels = pd.Series([0, 1, 0, 1])
        result = decision_metrics(labels, scores.gt(0).astype(int), scores)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["roc_auc"], 0.75)
