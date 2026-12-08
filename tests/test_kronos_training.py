"""Tests for split bounds and causal normalization of native token sequences."""

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from src.training.kronos import token_windows


class RecordingTokenizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def encode(self, batch, half):
        self.batch = batch.clone()
        self.gradient_enabled = torch.is_grad_enabled()
        token = torch.zeros(batch.shape[:2], dtype=torch.long)
        return token, token


class TokenWindowTests(unittest.TestCase):
    def test_bounds_and_prefix_normalization(self):
        dates = pd.date_range("2024-01-01", periods=6)
        bars = pd.DataFrame({name: np.arange(1, 7, dtype=float)
                             for name in ("open", "high", "low", "close", "volume")}, index=dates)
        rows = pd.DataFrame([SimpleNamespace(decision_time=dates[2], label_end=dates[4]).__dict__])
        tokenizer = RecordingTokenizer()
        stamps = lambda index: pd.DataFrame({"day": index.dt.day})
        args = (rows, 3, 2, 5, tokenizer, stamps, "cpu", 16)
        token_windows(bars, *args, (dates[0], dates[5]))
        prefix = tokenizer.batch[:, :3].clone()
        self.assertFalse(tokenizer.weight.requires_grad)
        self.assertFalse(tokenizer.gradient_enabled)
        bars.loc[dates[3]:] *= 100
        token_windows(bars, *args, (dates[0], dates[5]))
        torch.testing.assert_close(tokenizer.batch[:, :3], prefix)
        with self.assertRaisesRegex(ValueError, "crosses"):
            token_windows(bars, *args, (dates[0], dates[4]))
