"""Compact networks that accept [batch, sessions, features] windows."""

import numpy as np
import torch
from torch import nn


class WindowClassifier(nn.Module):
    """Map each window to one output: a HOLD logit, or a standardized price target."""

    @torch.inference_mode()
    def predict_outputs(self, inputs: np.ndarray) -> np.ndarray:
        """Return raw outputs for standardized windows in the supplied order."""
        self.eval()
        device = next(self.parameters()).device
        windows = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        return self(windows).cpu().numpy()

    def predict_scores(self, inputs: np.ndarray) -> np.ndarray:
        """Return HOLD probabilities for a model trained as a classifier."""
        return torch.from_numpy(self.predict_outputs(inputs)).sigmoid().numpy()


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


class LSTM(WindowClassifier):
    """Read the window one session at a time and predict from the final hidden state.

    The LSTM keeps a memory (cell state) that gates decide to keep, overwrite or expose at
    every session, so it can carry information across the whole 60-session window instead
    of the CNN's five-session reach. Only the hidden state after the last session, the
    decision close, feeds the output layer.
    """

    def __init__(self, features: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        if hidden_size < 1 or num_layers < 1 or not 0 <= dropout < 1:
            raise ValueError("Expected a positive size and layer count and dropout in [0, 1).")
        # PyTorch applies dropout only between stacked layers.
        self.recurrent = nn.LSTM(
            features, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.recurrent(windows)
        return self.output(hidden[-1]).squeeze(-1)
