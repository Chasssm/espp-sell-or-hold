"""Causal per-ticker features and fixed-size supervised input windows."""

import numpy as np
import pandas as pd

from src.features.technical import TECHNICAL_FEATURES


def build_features(bars: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compute scale-free features available after the session close."""
    period = config["rolling_sessions"]
    if type(period) is not int or period < 2:
        raise ValueError("rolling_sessions must be an integer of at least two.")
    close = bars["adj_close"]
    returns = close.pct_change(fill_method=None)
    volume = bars["volume"]
    # Opt-in feature: computed for every config but used only when listed in names.
    # Zero volume gives a non-finite value, and build_windows drops such windows.
    with np.errstate(divide="ignore"):
        relative_volume = np.log(volume / volume.rolling(period).mean())
    available = pd.DataFrame({
        "return_1d": returns,
        "close_to_mean": close / close.rolling(period).mean() - 1,
        "return_volatility": returns.rolling(period).std(),
        "intraday_range": (bars["high"] - bars["low"]) / bars["close"],
        "open_to_close": bars["close"] / bars["open"] - 1,
        "relative_volume": relative_volume,
    }, index=bars.index)
    if "vix_close" in bars:
        # Opt-in market fear level; needs data.context.vix (see load_ohlcv).
        available["log_vix"] = np.log(bars["vix_close"])
    names = config["names"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Select a nonempty list of unique features.")
    if "log_vix" in names and "log_vix" not in available:
        raise KeyError("log_vix needs a vix_close column; set data.context.vix to ^VIX.")
    unknown = set(names) - set(available) - set(TECHNICAL_FEATURES)
    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}")
    # Opt-in technical indicators are computed only when listed in names.
    for name in names:
        if name in TECHNICAL_FEATURES:
            available[name] = TECHNICAL_FEATURES[name](bars)
    return available.loc[:, names]


def build_windows(
    ticker: str, bars: pd.DataFrame, config: dict, horizon: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return finite feature windows and outcome endpoints without choosing labels."""
    lookback = config["lookback_sessions"]
    if type(lookback) is not int or type(horizon) is not int or min(lookback, horizon) < 1:
        raise ValueError("Lookback and horizon must be positive integer session counts.")
    if not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("Bars must have sorted unique session dates.")
    features = build_features(bars, config).to_numpy(dtype=float)
    valid_bars = bars[["open", "high", "low", "close", "adj_close", "volume"]].notna().all(axis=1)
    windows, rows = [], []
    for position in range(lookback - 1, len(bars) - horizon):
        end = position + horizon
        window = features[position - lookback + 1:position + 1]
        if np.isfinite(window).all() and valid_bars.iloc[position - lookback + 1:end + 1].all():
            windows.append(window)
            rows.append((ticker, bars.index[position], bars.index[end]))
    shape = (len(windows), lookback, features.shape[1])
    metadata = pd.DataFrame(rows, columns=["ticker", "decision_time", "label_end"])
    return np.asarray(windows, dtype=float).reshape(shape), metadata
