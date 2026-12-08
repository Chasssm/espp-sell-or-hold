"""Interface for fitting or fine-tuning decision models."""

from typing import Any

import pandas as pd

from src.models.interfaces import DecisionModel


def fit_model(
    model: DecisionModel,
    training_examples: pd.DataFrame,
    validation_examples: pd.DataFrame,
    config: dict[str, Any],
) -> DecisionModel:
    """Fit on training examples and use validation for model selection."""
    # TODO: Add training and checkpointing for supported model families.
    raise NotImplementedError
