"""Hand-computed checks that each feature matches its documented formula."""

from statistics import stdev
import unittest

import numpy as np
import pandas as pd

from src.features.windows import build_features, build_windows

NAMES = ["return_1d", "close_to_mean", "return_volatility", "intraday_range", "open_to_close"]
CONFIG = {"names": NAMES, "rolling_sessions": 3, "lookback_sessions": 2}


def bars():
    """Four sessions whose adjusted close differs from close, as after a dividend."""
    return pd.DataFrame({
        "open": [10.0, 10.5, 12.5, 9.5],
        "high": [10.5, 11.5, 12.5, 10.0],
        "low": [9.5, 10.0, 11.5, 8.5],
        "close": [10.0, 11.0, 12.0, 9.0],
        "adj_close": [8.0, 10.0, 12.0, 9.0],
        "volume": [100, 100, 100, 100],
    }, index=pd.bdate_range("2024-01-01", periods=4))


class FeatureFormulaTests(unittest.TestCase):
    def setUp(self):
        self.features = build_features(bars(), CONFIG)

    def test_return_uses_adjusted_close(self):
        expected = [np.nan, 10 / 8 - 1, 12 / 10 - 1, 9 / 12 - 1]
        np.testing.assert_allclose(self.features.return_1d, expected)

    def test_close_to_mean_uses_trailing_adjusted_average(self):
        expected = [np.nan, np.nan, 12 / ((8 + 10 + 12) / 3) - 1, 9 / ((10 + 12 + 9) / 3) - 1]
        np.testing.assert_allclose(self.features.close_to_mean, expected)

    def test_volatility_is_sample_std_of_trailing_returns(self):
        returns = [10 / 8 - 1, 12 / 10 - 1, 9 / 12 - 1]
        # Three returns are needed, so the first full value appears on the fourth session.
        expected = [np.nan, np.nan, np.nan, stdev(returns)]
        np.testing.assert_allclose(self.features.return_volatility, expected)

    def test_intraday_features_use_same_session_raw_prices(self):
        np.testing.assert_allclose(self.features.intraday_range, [1 / 10, 1.5 / 11, 1 / 12, 1.5 / 9])
        np.testing.assert_allclose(self.features.open_to_close, [0.0, 11 / 10.5 - 1, 12 / 12.5 - 1, 9 / 9.5 - 1])

    def test_features_follow_configured_names_and_order(self):
        selected = build_features(bars(), {**CONFIG, "names": ["open_to_close", "return_1d"]})
        self.assertEqual(selected.columns.tolist(), ["open_to_close", "return_1d"])
        with self.assertRaisesRegex(ValueError, "Unknown features"):
            build_features(bars(), {**CONFIG, "names": ["not_a_feature"]})

    def test_window_holds_the_last_lookback_rows_ending_at_decision(self):
        config = {**CONFIG, "names": ["return_1d", "intraday_range"]}
        windows, rows = build_windows("MRVL", bars(), config, horizon=1)
        # The first return is undefined, so only the third session has a complete
        # two-row window that is followed by an outcome session.
        self.assertEqual(rows.decision_time.tolist(), [bars().index[2]])
        expected = self.features[["return_1d", "intraday_range"]].iloc[1:3].to_numpy()
        np.testing.assert_allclose(windows[0], expected)

    def test_log_vix_is_opt_in_and_uses_same_session_vix(self):
        with_vix = bars().assign(vix_close=[20.0, 25.0, 40.0, 30.0])
        selected = build_features(with_vix, {**CONFIG, "names": ["return_1d", "log_vix"]})
        np.testing.assert_allclose(selected.log_vix, np.log([20.0, 25.0, 40.0, 30.0]))
        # Without the column the default features are unchanged and log_vix is refused.
        pd.testing.assert_frame_equal(build_features(with_vix, CONFIG), self.features)
        with self.assertRaisesRegex(KeyError, "data.context.vix"):
            build_features(bars(), {**CONFIG, "names": ["log_vix"]})
