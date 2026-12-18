"""Tests for plan overrides and the walk-forward success rule."""

import unittest

import pandas as pd

from scripts.run_price_models import training_settings
from scripts.walk_forward_price import apply_overrides, summarize


class OverrideTests(unittest.TestCase):
    def test_dotted_keys_replace_values_without_touching_the_base(self):
        base = {"features": {"lookback_sessions": 60, "names": ["a"]}, "data": {"start_date": "2019"}}
        result = apply_overrides(base, {"features.lookback_sessions": 20, "data.context": {"vix": "^VIX"}})
        self.assertEqual(result["features"], {"lookback_sessions": 20, "names": ["a"]})
        self.assertEqual(result["data"]["context"], {"vix": "^VIX"})
        self.assertEqual(base["features"]["lookback_sessions"], 60)
        with self.assertRaises(KeyError):
            apply_overrides(base, {"missing.key": 1})


class TrainingSettingsTests(unittest.TestCase):
    def test_per_model_settings_replace_shared_ones_for_that_network_only(self):
        config = {"neural_training": {"learning_rate": 0.001, "gradient_clip": None, "batch_size": 32,
                                      "per_model": {"lstm": {"learning_rate": 0.0003, "gradient_clip": 1.0}}}}
        lstm, mlp = training_settings(config, "lstm"), training_settings(config, "mlp")
        self.assertEqual((lstm["learning_rate"], lstm["gradient_clip"], lstm["batch_size"]), (0.0003, 1.0, 32))
        self.assertEqual((mlp["learning_rate"], mlp["gradient_clip"]), (0.001, None))
        self.assertNotIn("per_model", lstm)


class RuleTests(unittest.TestCase):
    def records(self, a1_errors, a1_return):
        rows = []
        for fold in range(7):
            for variant, error, ret in (("A0", 1.0, 0.01), ("A1", a1_errors[fold], a1_return)):
                for seed in (1, 2):
                    rows.append({"variant": variant, "model": "lstm", "fold": f"f{fold}", "seed": seed,
                                 "log_mse": error, "price_mae": 0, "direction_accuracy": 0, "roc_auc": 0.5,
                                 "hold_rate": 0, "mean_excess_return": ret, "worst_excess_return": 0})
        return pd.DataFrame(rows)

    plan = {"success_rule": {"baseline": "A0", "networks": ["lstm"], "min_folds_better": 5, "min_networks_passing": 1}}

    def test_passes_with_lower_error_in_five_folds_and_no_lower_return(self):
        _, checks = summarize(self.records([0.9] * 5 + [1.05] * 2, 0.01), self.plan)
        self.assertEqual(checks.folds_better.item(), 5)
        self.assertTrue(checks.passes.item())

    def test_fails_on_four_folds_or_a_lower_return(self):
        _, checks = summarize(self.records([0.5] * 4 + [1.05] * 3, 0.01), self.plan)
        self.assertFalse(checks.passes.item())
        _, checks = summarize(self.records([0.9] * 7, 0.0), self.plan)
        self.assertFalse(checks.passes.item())

    def test_without_a_rule_only_the_summary_is_returned(self):
        summary, checks = summarize(self.records([0.9] * 7, 0.01), {})
        self.assertEqual(set(summary.variant), {"A0", "A1"})
        self.assertTrue(checks.empty)


if __name__ == "__main__":
    unittest.main()
