"""Feature, outcome, and preprocessing entry points."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features.labels import build_labels as build_labels
from src.features.windows import build_features as build_features, build_windows


def prepare_splits(
    histories: dict[str, pd.DataFrame], config: dict,
    *, train_tickers: set[str] | None = None, evaluation_tickers: set[str] | None = None,
    include_all_validation: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, pd.DataFrame]], StandardScaler]:
    """Pool eligible windows and fit the scaler exclusively on training windows."""
    from src.data.splits import split_examples

    if not histories:
        raise ValueError("Provide at least one ticker history.")
    for selection in (train_tickers, evaluation_tickers):
        if selection is not None and (not selection or not selection.issubset(histories)):
            raise ValueError("Select a nonempty subset of the supplied histories.")
    pairs = [
        build_windows(ticker, bars, config["features"], config["labels"]["horizon_sessions"])
        for ticker, bars in histories.items()
    ]
    if config["labels"].get("strategy") == "terminal_excess_return":
        labeled_pairs = []
        for bars, (inputs, rows) in zip(histories.values(), pairs, strict=True):
            outcomes = build_labels(bars, config["labels"])
            joined = rows.join(outcomes, on="decision_time", rsuffix="_outcome")
            eligible = joined.label.notna() & joined.label_end.eq(joined.label_end_outcome)
            labeled = joined.loc[eligible].drop(columns="label_end_outcome").copy()
            labeled["label"] = labeled.label.astype(int)
            labeled_pairs.append((inputs[eligible.to_numpy()], labeled))
        pairs = labeled_pairs
    windows = np.concatenate([pair[0] for pair in pairs])
    metadata = pd.concat([pair[1] for pair in pairs], ignore_index=True)
    train, validation, test = split_examples(metadata, config["split"])
    if train_tickers is not None:
        train = train.loc[train.ticker.isin(train_tickers)]
    if evaluation_tickers is not None:
        test = test.loc[test.ticker.isin(evaluation_tickers)]
    if train_tickers is not None and not include_all_validation:
        validation = validation.loc[validation.ticker.isin(train_tickers)]
    if train.empty:
        raise ValueError("No eligible training windows.")
    feature_count = windows.shape[-1]
    scaler = StandardScaler().fit(windows[train.index].reshape(-1, feature_count))
    result = {}
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        values = windows[rows.index]
        if len(values):
            values = scaler.transform(values.reshape(-1, feature_count)).reshape(values.shape)
        result[name] = (values, rows.reset_index(drop=True))
    return result, scaler
