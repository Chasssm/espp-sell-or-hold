"""Causal, scale-free technical indicators for one ticker's daily bars.

Every indicator uses only bars up to and including its session. Rolling windows and
smoothed averages stay NaN until their full lookback is available, so build_windows
drops windows that would otherwise see a partly warmed-up value.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd


def _wilder(values: pd.Series, sessions: int) -> pd.Series:
    """Wilder's smoothing: an exponential average with weight 1 / sessions."""
    return values.ewm(alpha=1 / sessions, adjust=False, min_periods=sessions).mean()


def close_to_moving_average(bars: pd.DataFrame, sessions: int) -> pd.Series:
    """Relative distance of the adjusted close from its simple moving average."""
    close = bars["adj_close"]
    return close / close.rolling(sessions).mean() - 1


def range_position(bars: pd.DataFrame, sessions: int) -> pd.Series:
    """Where the close sits between the period's lowest low (0) and highest high (1)."""
    low, high = bars["low"].rolling(sessions).min(), bars["high"].rolling(sessions).max()
    return ((bars["close"] - low) / (high - low)).replace([np.inf, -np.inf], np.nan)


def average_true_range(bars: pd.DataFrame, sessions: int) -> pd.Series:
    """Wilder's average true range, including overnight gaps, relative to the close."""
    previous = bars["close"].shift(1)
    top = pd.concat([bars["high"], previous], axis=1).max(axis=1, skipna=False)
    bottom = pd.concat([bars["low"], previous], axis=1).min(axis=1, skipna=False)
    return _wilder(top - bottom, sessions) / bars["close"]


def relative_strength(bars: pd.DataFrame, sessions: int) -> pd.Series:
    """Wilder's RSI on adjusted closes, scaled to [0, 1]."""
    change = bars["adj_close"].diff()
    gain, loss = _wilder(change.clip(lower=0), sessions), _wilder((-change).clip(lower=0), sessions)
    return (gain / (gain + loss)).replace([np.inf, -np.inf], np.nan)


def percentage_price_oscillator(bars: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    """MACD line divided by the slow exponential average of adjusted closes."""
    close = bars["adj_close"]
    fast_average = close.ewm(span=fast, adjust=False, min_periods=slow).mean()
    slow_average = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    return fast_average / slow_average - 1


def _ema(values: pd.Series, span: int) -> pd.Series:
    """Exponential average that waits for span observations."""
    return values.ewm(span=span, adjust=False, min_periods=span).mean()


def _tdx_sma(values: pd.Series, sessions: int, weight: int = 1) -> pd.Series:
    """TongDaXin SMA(X, N, M): an exponential average with weight M / N."""
    return values.ewm(alpha=weight / sessions, adjust=False, min_periods=sessions).mean()


def _signed_log(values: pd.Series) -> pd.Series:
    """Compress heavy tails while keeping sign and order."""
    return np.sign(values) * np.log1p(values.abs())


def _finite(values: pd.Series) -> pd.Series:
    return values.replace([np.inf, -np.inf], np.nan)


# The four futu_* indicators below are adapted from user-supplied formulas in the
# TongDaXin style that Futu charts use. The names follow the original indicators, but
# every value comes from open, high, low, and close only; none measures who is trading.
# Changes from the supplied code: results stay pandas Series, rolling extremes and
# averages wait for full windows, undefined ratios stay NaN instead of becoming 0 or 50,
# and the two heavy-tailed scores are compressed with a signed log.

def futu_big_money(bars: pd.DataFrame) -> pd.Series:
    """Oversold score: large when the low revisits its 30-session low after falling lows."""
    high, low, close = bars["high"], bars["low"], bars["close"]
    levels = [_ema(high.rolling(n).max(), 21) for n in (500, 250, 90)]
    levels += [_ema(low.rolling(n).min(), 21) for n in (500, 250, 90)]
    weights = (
        (0.558, 0.558, 0.558, 0.96, 0.96, 0.96),
        (0.55, 0.55, 0.65, 1.25, 1.23, 1.20),
        (0.68, 0.68, 0.68, 1.30, 1.30, 1.30),
    )
    blends = [_ema(sum(w * level for w, level in zip(row, levels)) / 6.0, 21) for row in weights]
    anchor = _ema((blends[0] * 3.0 + blends[1] * 2.0 + blends[2]) / 6.0 * 1.738, 21)
    change = low.diff()
    ratio = _finite(_tdx_sma(change.abs(), 3) / _tdx_sma(change.clip(lower=0), 3) * 100.0)
    # Deep below the long-run anchor, the ratio is weighted 100 times more than elsewhere.
    factor = pd.Series(np.where(close * 1.35 <= anchor, 10.0, 0.1), index=close.index)
    swing = _ema((ratio * factor).where(anchor.notna()), 3)
    recent_low, peak = low.rolling(30).min(), swing.rolling(30).max()
    raw = ((swing + peak * 2.0) / 2.0).where(low <= recent_low, 0.0)
    score = _ema(raw.where(recent_low.notna() & peak.notna()), 3) / 618.0
    return _signed_log(score.clip(lower=0.0))


def futu_avar51(bars: pd.DataFrame) -> pd.Series:
    """Overbought score: nonzero when the high reaches its 33-session high; never positive."""
    high, low, close, open_ = bars["high"], bars["low"], bars["close"], bars["open"]
    previous_price = ((low + open_ + close + high) / 4.0).shift(1)
    change = high - previous_price
    ratio = _finite(_tdx_sma(change.abs(), 13) / _tdx_sma(change.clip(upper=0.0), 10))
    smooth = _ema(ratio, 10)
    peak = high.rolling(33).max()
    raw = smooth.where(high >= peak, 0.0).where(peak.notna() & smooth.notna())
    return _signed_log(_ema(raw, 3))


def futu_mm(bars: pd.DataFrame) -> pd.Series:
    """Distance of the close below its 55-session high, as a percent of that range."""
    high, low = bars["high"].rolling(55).max(), bars["low"].rolling(55).min()
    return _finite(100.0 * (high - bars["close"]) / (high - low))


def futu_retail(bars: pd.DataFrame) -> pd.Series:
    """Six-session average of the KDJ J line of a 34-session stochastic."""
    high, low = bars["high"].rolling(34).max(), bars["low"].rolling(34).min()
    position = _finite(100.0 * (bars["close"] - low) / (high - low))
    k = _tdx_sma(position, 3)
    d = _tdx_sma(k, 3)
    return _ema(3.0 * k - 2.0 * d, 6)


TECHNICAL_FEATURES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "close_to_ma_50": lambda bars: close_to_moving_average(bars, 50),
    "close_to_ma_200": lambda bars: close_to_moving_average(bars, 200),
    "range_position_252": lambda bars: range_position(bars, 252),
    "atr_14": lambda bars: average_true_range(bars, 14),
    "rsi_14": lambda bars: relative_strength(bars, 14),
    "ppo_12_26": lambda bars: percentage_price_oscillator(bars, 12, 26),
    "futu_big_money": futu_big_money,
    "futu_avar51": futu_avar51,
    "futu_mm": futu_mm,
    "futu_retail": futu_retail,
}
