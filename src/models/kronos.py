"""Prepare strictly historical OHLCV inputs and interpret Kronos forecasts."""

import numpy as np
import pandas as pd


def forecast_inputs(
    bars: pd.DataFrame, decision: pd.Timestamp, lookback: int, horizon: int,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Get past OHLCV and future session dates, with no future price inputs."""
    position = bars.index.get_loc(decision)
    first = position - lookback + 1
    last = position + horizon
    if first < 0 or last >= len(bars):
        raise ValueError("Insufficient history or session dates for the requested window.")
    history = bars.iloc[first:position + 1].loc[:, ["open", "high", "low", "close", "volume"]].copy()
    return history, history.index.to_series().reset_index(drop=True), pd.Series(bars.index[position + 1:last + 1])


def predicted_excess_return(forecast: pd.DataFrame) -> float:
    """Estimate the price-only excess return from first open to final close."""
    entry, exit_price = float(forecast.open.iloc[0]), float(forecast.close.iloc[-1])
    if not np.isfinite([entry, exit_price]).all() or min(entry, exit_price) <= 0:
        raise ValueError("Expected finite positive forecast execution prices.")
    return exit_price / entry - 1
