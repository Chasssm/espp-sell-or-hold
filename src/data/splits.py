"""Chronological assignment with purging on the inclusive label endpoint."""

import pandas as pd


def split_examples(examples: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split decision dates and label endpoints into half-open configured ranges."""
    boundaries = pd.DatetimeIndex([config[key] for key in ("train_start", "validation_start", "test_start", "test_end")])
    if boundaries.hasnans or not boundaries.is_monotonic_increasing or not boundaries.is_unique:
        raise ValueError("Split boundaries must be valid and strictly increasing.")
    decisions = pd.DatetimeIndex(examples["decision_time"])
    endpoints = pd.DatetimeIndex(examples["label_end"])
    if decisions.hasnans or ((endpoints < decisions) & endpoints.notna()).any():
        raise ValueError("Invalid decision or label endpoint.")
    return tuple(
        examples.loc[(decisions >= left) & (decisions < right) & (endpoints < right)].copy()
        for left, right in zip(boundaries[:-1], boundaries[1:])
    )
