"""Turn HOLD probabilities into SELL/HOLD actions."""

import numpy as np
import pandas as pd


def trailing_median_models(evaluation: dict) -> set[str]:
    """Return the models configured to use the trailing-median rule (none by default)."""
    return set(evaluation.get("trailing_median", {}).get("models", []))


def trailing_median_actions(
    scores: pd.Series, decision_times: pd.Series, reference: pd.Series, sessions: int,
) -> pd.Series:
    """Hold when a score is at or above the median of the model's own recent scores.

    reference holds the same model's scores on every available window, indexed by decision
    date. For each decision, only the `sessions` reference dates strictly before it are used.
    Those scores need features but no outcomes, so the rule uses no future information. It
    removes slow drift in the score level, which otherwise makes a fixed cutoff hold almost
    every window.
    """
    if type(sessions) is not int or sessions < 1:
        raise ValueError("sessions must be a positive integer.")
    if not reference.index.is_monotonic_increasing or not reference.index.is_unique:
        raise ValueError("Reference scores need sorted unique decision dates.")
    if len(scores) != len(decision_times):
        raise ValueError("Expected one decision date per score.")
    dates = pd.DatetimeIndex(decision_times)
    ends = reference.index.searchsorted(dates, side="left")  # first reference date >= decision
    if (ends < sessions).any():
        raise ValueError(f"Fewer than {sessions} earlier reference scores for some decisions.")
    values = reference.to_numpy()
    medians = np.array([np.median(values[end - sessions:end]) for end in ends])
    return pd.Series((scores.to_numpy() >= medians).astype(int), index=scores.index)


def decide(
    name: str, scores: pd.Series, decision_times: pd.Series, evaluation: dict,
    reference: pd.Series | None = None,
) -> pd.Series:
    """Apply the configured rule for one model: fixed cutoff unless opted in."""
    if name in trailing_median_models(evaluation):
        if reference is None:
            raise ValueError(f"{name} uses the trailing-median rule but has no reference scores.")
        return trailing_median_actions(scores, decision_times, reference, evaluation["trailing_median"]["sessions"])
    return scores.ge(evaluation["decision_threshold"]).astype(int)
