"""Shared validation classification metrics with HOLD as the positive class."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


def classification_metrics(labels: pd.Series, scores: pd.Series, threshold: float) -> dict[str, float | None]:
    """Score aligned decisions, using zero for undefined precision, recall, or F1."""
    if labels.empty or not labels.index.equals(scores.index):
        raise ValueError("Expected nonempty labels and scores with identical indexes.")
    if not labels.isin([0, 1]).all() or not scores.between(0, 1).all() or not 0 < threshold < 1:
        raise ValueError("Expected binary labels, probability scores, and a threshold between zero and one.")
    return decision_metrics(labels, scores.ge(threshold).astype(int), scores)


def decision_metrics(labels: pd.Series, predicted: pd.Series, scores: pd.Series) -> dict[str, float | None]:
    """Evaluate binary actions and arbitrary finite ranking scores."""
    if labels.empty or not labels.index.equals(predicted.index) or not labels.index.equals(scores.index):
        raise ValueError("Expected aligned labels, decisions, and ranking scores.")
    if not labels.isin([0, 1]).all() or not predicted.isin([0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Expected binary actions and finite scores.")
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else None,
    }
