"""Smoke tests for neural shapes, early stopping, and score alignment."""

import unittest

import numpy as np
import torch

from src.models.neural import CNN1D, MLP
from src.training.neural import early_stopping_tickers, fit_classifier


class NeuralTests(unittest.TestCase):
    def test_both_models_return_one_logit_and_backpropagate(self):
        windows = torch.ones(3, 60, 5)
        for model in (MLP(60, 5), CNN1D(5)):
            with self.subTest(model=type(model).__name__):
                logits = model(windows)
                self.assertEqual(logits.shape, (3,))
                logits.sum().backward()
                self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_early_stop_restores_best_epoch(self):
        torch.manual_seed(42)
        windows = np.zeros((4, 6, 2), dtype=np.float32)
        labels = np.array([0, 1, 0, 1])
        model = MLP(6, 2)
        history, epoch = fit_classifier(
            model, (windows, labels), (windows, labels),
            {"batch_size": 2, "learning_rate": 0.0, "max_epochs": 10, "patience": 2},
            torch.device("cpu"), 42,
        )
        self.assertEqual(epoch, 1)
        self.assertEqual(len(history), 3)
        scores = model.predict_scores(windows)
        self.assertEqual(scores.shape, (4,))
        self.assertTrue(np.all((scores >= 0) & (scores <= 1)))

    def test_early_stopping_uses_scored_tickers_unless_held_out(self):
        peers = {"AMD", "NVDA"}
        self.assertEqual(early_stopping_tickers({"MRVL"}, {"MRVL"}), {"MRVL"})
        self.assertEqual(early_stopping_tickers({"MRVL"} | peers, {"MRVL"}), {"MRVL"})
        self.assertEqual(early_stopping_tickers(peers, {"MRVL"}), peers)
        with self.assertRaises(ValueError):
            early_stopping_tickers(set(), {"MRVL"})
