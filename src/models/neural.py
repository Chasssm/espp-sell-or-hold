"""Compact classifiers that accept [batch, sessions, features] windows."""

import numpy as np
import torch
from torch import nn


class WindowClassifier(nn.Module):
    """Return HOLD probabilities through the shared decision-model interface."""

    @torch.inference_mode()
    def predict_scores(self, inputs: np.ndarray) -> np.ndarray:
        """Score standardized windows in the supplied order."""
        self.eval()
        device = next(self.parameters()).device
        windows = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        return self(windows).sigmoid().cpu().numpy()


class MLP(WindowClassifier):
    """Flatten each window and project it to a single logit."""

    def __init__(self, sessions: int, features: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(), nn.Linear(sessions * features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return self.layers(windows).squeeze(-1)


class CNN1D(WindowClassifier):
    """Convolve over sessions, then average the temporal activations."""

    def __init__(self, features: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(features, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 1),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return self.layers(windows.transpose(1, 2)).squeeze(-1)
