"""Offline tests for causal, fully warmed-up technical indicators."""

import unittest

import numpy as np
import pandas as pd

from src.features.technical import TECHNICAL_FEATURES, range_position
from src.features.windows import build_features


def bars(count=900, seed=3):
    rng = np.random.default_rng(seed)
    close = 30 * np.exp(np.cumsum(rng.normal(0, 0.02, count)))
    open_ = close * np.exp(rng.normal(0, 0.01, count))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, count))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, count))
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close, "adj_close": close * 0.97,
        "volume": rng.integers(1_000, 5_000, count).astype(float),
    }, index=pd.bdate_range("2015-01-01", periods=count))


# Sessions before the first value can exist, from each indicator's longest lookback.
WARMUP = {
    "close_to_ma_50": 49, "close_to_ma_200": 199, "range_position_252": 251, "atr_14": 14,
    "rsi_14": 14, "ppo_12_26": 25, "futu_big_money": 499, "futu_avar51": 32,
    "futu_mm": 54, "futu_retail": 33,
}


class TechnicalFeatureTests(unittest.TestCase):
    def test_later_prices_never_change_earlier_values(self):
        original = bars()
        changed = original.copy()
        cutoff = original.index[700]
        changed.loc[changed.index > cutoff, ["open", "high", "low", "close", "adj_close"]] *= 3
        for name, indicator in TECHNICAL_FEATURES.items():
            pd.testing.assert_series_equal(
                indicator(original).loc[:cutoff], indicator(changed).loc[:cutoff], obj=name,
            )

    def test_values_wait_for_full_lookback_then_stay_finite(self):
        frame = bars()
        self.assertEqual(set(WARMUP), set(TECHNICAL_FEATURES))
        for name, indicator in TECHNICAL_FEATURES.items():
            values = indicator(frame)
            self.assertTrue(values.iloc[:WARMUP[name]].isna().all(), name)
            self.assertTrue(np.isfinite(values.iloc[650:]).all(), name)

    def test_indicator_ranges_and_identities(self):
        frame = bars()
        values = {name: indicator(frame).iloc[650:] for name, indicator in TECHNICAL_FEATURES.items()}
        for name in ("range_position_252", "rsi_14"):
            self.assertTrue(values[name].between(0, 1).all(), name)
        self.assertTrue(values["atr_14"].gt(0).all())
        self.assertTrue(values["futu_big_money"].ge(0).all())
        self.assertTrue(values["futu_avar51"].le(0).all())
        expected = 100 * (1 - range_position(frame, 55).iloc[650:])
        np.testing.assert_allclose(values["futu_mm"], expected, rtol=0, atol=1e-9)
        manual = frame.adj_close.iloc[800] / frame.adj_close.iloc[601:801].mean() - 1
        self.assertAlmostEqual(TECHNICAL_FEATURES["close_to_ma_200"](frame).iloc[800], manual)

    def test_indicators_are_opt_in_and_unknown_names_fail(self):
        config = {"rolling_sessions": 20, "names": ["return_1d", "rsi_14", "futu_mm"]}
        features = build_features(bars(), config)
        self.assertEqual(list(features.columns), config["names"])
        self.assertNotIn("rsi_14", build_features(bars(), {**config, "names": ["return_1d"]}).columns)
        with self.assertRaises(ValueError):
            build_features(bars(), {**config, "names": ["return_1d", "moon_phase"]})


if __name__ == "__main__":
    unittest.main()
