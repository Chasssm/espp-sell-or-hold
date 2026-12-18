"""Forecast errors in dollars and the HOLD/SELL decisions derived from price forecasts."""

import numpy as np
import pandas as pd

from src.evaluation.interfaces import decision_metrics


def price_actions(predicted_price: np.ndarray, decision_close: pd.Series, margin: float) -> pd.Series:
    """Hold when the predicted price exceeds the decision close by more than `margin`.

    Only the decision close is known when the decision is made; the next open, at which a
    sale would execute, is not, so the forecast is compared with the close.
    """
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("margin must be a finite non-negative fraction.")
    close = decision_close.to_numpy(float)
    return pd.Series((predicted_price > close * (1 + margin)).astype(int), index=decision_close.index)


def price_metrics(rows: pd.DataFrame, predicted_price: np.ndarray, margin: float) -> dict[str, float | None]:
    """Score dollar forecasts, their direction, and the HOLD/SELL decisions they imply.

    rows needs target_price, decision_close, label (realized HOLD outcome, used only for
    scoring) and excess_return (realized gain from holding instead of selling).
    """
    predicted = np.asarray(predicted_price, dtype=float)
    actual = rows.target_price.to_numpy(float)
    close = rows.decision_close.to_numpy(float)
    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise ValueError("Expected one finite predicted price per row.")
    error = predicted - actual
    actions = price_actions(predicted, rows.decision_close, margin)
    # Rank windows by predicted change so ROC-AUC is comparable with the classifiers.
    score = pd.Series(np.log(predicted / close), index=rows.index)
    return {
        "price_mae": float(np.abs(error).mean()),
        "price_rmse": float(np.sqrt((error ** 2).mean())),
        "price_mape": float(np.abs(error / actual).mean()),
        "direction_accuracy": float(np.mean((predicted > close) == (actual > close))),
        **decision_metrics(rows.label, actions, score),
        "hold_rate": float(actions.mean()),
        "mean_excess_return": float(np.where(actions.eq(1), rows.excess_return, 0.0).mean()),
    }
