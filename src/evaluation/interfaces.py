"""Interface for classification metrics."""

import pandas as pd


def classification_metrics(
    labels: pd.Series, scores: pd.Series, threshold: float
) -> dict[str, float | None]:
    """Return accuracy, precision, recall, F1, and ROC-AUC on aligned dates."""
    # TODO: Validate date alignment and handle single-class ROC-AUC.
    raise NotImplementedError
