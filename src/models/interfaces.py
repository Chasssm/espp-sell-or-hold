"""Shared scoring interface for baseline and deep learning models."""

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class DecisionModel(Protocol):
    """Score examples in the order supplied by the caller."""

    def predict_scores(self, inputs: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return one continuous positive-class score per example."""
        ...


def build_model(config: dict[str, Any]) -> DecisionModel:
    """Build the configured baseline, MLP, CNN, or foundation adapter."""
    # TODO: Add model families and validate checkpoint mode after the review.
    raise NotImplementedError
