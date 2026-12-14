"""Checks that the opt-in trailing-median rule is causal and leaves the default unchanged."""

import unittest

import pandas as pd

from src.evaluation.decision_rules import decide, trailing_median_actions

DATES = pd.bdate_range("2024-01-01", periods=8)
REFERENCE = pd.Series([0.1, 0.9, 0.3, 0.7, 0.5, 0.6, 0.2, 0.8], index=DATES)
FIXED = {"decision_threshold": 0.5}
TRAILING = {**FIXED, "trailing_median": {"models": ["cnn1d"], "sessions": 3}}


class TrailingMedianTests(unittest.TestCase):
    def test_compares_with_median_of_earlier_dates_only(self):
        decisions = pd.Series([DATES[3], DATES[6]])
        scores = pd.Series([0.31, 0.49])
        actions = trailing_median_actions(scores, decisions, REFERENCE, 3)
        # Before DATES[3]: 0.1, 0.9, 0.3 -> median 0.3, so 0.31 holds.
        # Before DATES[6]: 0.7, 0.5, 0.6 -> median 0.6, so 0.49 sells.
        self.assertEqual(actions.tolist(), [1, 0])

    def test_later_scores_do_not_change_earlier_decisions(self):
        decisions, scores = pd.Series([DATES[3]]), pd.Series([0.31])
        changed = REFERENCE.copy()
        changed.iloc[3:] = [5.0, -5.0, 5.0, -5.0, 5.0]
        self.assertEqual(trailing_median_actions(scores, decisions, REFERENCE, 3).tolist(),
                         trailing_median_actions(scores, decisions, changed, 3).tolist())

    def test_rejects_too_little_history(self):
        with self.assertRaisesRegex(ValueError, "Fewer than 3"):
            trailing_median_actions(pd.Series([0.5]), pd.Series([DATES[2]]), REFERENCE, 3)

    def test_only_listed_models_use_the_rule(self):
        decisions, scores = pd.Series([DATES[6]]), pd.Series([0.55])
        # Default config: fixed 0.5 cutoff for every model.
        self.assertEqual(decide("cnn1d", scores, decisions, FIXED).tolist(), [1])
        # Opted in: 0.55 is below the trailing median of 0.6, so the CNN sells.
        self.assertEqual(decide("cnn1d", scores, decisions, TRAILING, REFERENCE).tolist(), [0])
        # A model that is not listed keeps the fixed cutoff.
        self.assertEqual(decide("mlp", scores, decisions, TRAILING).tolist(), [1])
        with self.assertRaisesRegex(ValueError, "no reference scores"):
            decide("cnn1d", scores, decisions, TRAILING)


if __name__ == "__main__":
    unittest.main()
