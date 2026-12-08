"""Download and cache validated daily bars by ticker and request range."""

from collections.abc import Callable
from datetime import date
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


COLUMNS = ("open", "high", "low", "close", "adj_close", "volume", "dividends", "stock_splits")


def validate_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize session dates, reject conflicting duplicates, and retain missing bars."""
    frame = frame.copy()
    frame.columns = frame.columns.str.lower().str.replace(" ", "_")
    if not frame.columns.is_unique or not set(COLUMNS).issubset(frame.columns):
        raise ValueError("Expected unique OHLCV, adjusted close, and corporate-action columns.")
    frame = frame.loc[:, list(COLUMNS)].apply(pd.to_numeric, errors="raise")
    dates = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    if dates.hasnans:
        raise ValueError("Session dates must be valid.")
    frame.index = dates.rename("session")
    frame = frame.sort_index()
    duplicates = frame.loc[frame.index.duplicated(keep=False)]
    if not duplicates.empty and duplicates.groupby(level=0).nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting bars for the same session.")
    frame = frame.loc[~frame.index.duplicated()]
    measures = frame[list(COLUMNS[:6])]
    if np.isinf(frame.to_numpy(dtype=float)).any() or (measures.iloc[:, :5] <= 0).any().any():
        raise ValueError("Prices must be positive and bars must not contain infinity.")
    if (frame[["volume", "stock_splits"]] < 0).any().any():
        raise ValueError("Volume and split ratios must be nonnegative.")
    complete = measures.notna().all(axis=1)
    ohlc = frame.loc[complete]
    if ((ohlc.high < ohlc[["open", "low", "close"]].max(axis=1)) |
            (ohlc.low > ohlc[["open", "close"]].min(axis=1))).any():
        raise ValueError("Inconsistent OHLC values.")
    if ohlc.empty:
        raise ValueError("No complete daily bars were returned.")
    frame.loc[~complete, measures.columns] = np.nan
    return frame.loc[ohlc.index[0]:ohlc.index[-1]]


def _yahoo_history(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(ticker).history(
        start=start, end=end, interval="1d", auto_adjust=False, actions=True,
        keepna=True, raise_errors=True, timeout=15,
    )


def load_daily_bars(
    ticker: str, start: str, end: str, cache_dir: Path, *, refresh: bool = False,
    fetch: Callable[[str, str, str], pd.DataFrame] = _yahoo_history,
) -> pd.DataFrame:
    """Return daily bars for [start, end), reusing the exact request snapshot."""
    ticker = ticker.strip().upper()
    start, end = date.fromisoformat(start).isoformat(), date.fromisoformat(end).isoformat()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.^=\-]{0,31}", ticker) or start >= end:
        raise ValueError("Invalid ticker or date range.")
    cache = Path(cache_dir) / f"v1_{ticker}_{start}_{end}.csv"
    cached = cache.is_file() and not refresh
    source = pd.read_csv(cache, index_col="session", parse_dates=["session"]) if cached else fetch(ticker, start, end)
    bars = validate_bars(source)
    if bars.index[0] < pd.Timestamp(start) or bars.index[-1] >= pd.Timestamp(end):
        raise ValueError("Provider returned bars outside the requested range.")
    if not cached:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=cache.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            bars.to_csv(temporary)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    return bars


def align_sessions(
    histories: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex | None = None,
) -> dict[str, pd.DataFrame]:
    """Expose missing sessions within each history without extending listing bounds."""
    if sessions is None:
        sessions = pd.DatetimeIndex([])
        for bars in histories.values():
            sessions = sessions.union(bars.index)
    if not sessions.is_unique or not sessions.is_monotonic_increasing or sessions.hasnans:
        raise ValueError("Expected sorted unique valid session dates.")
    aligned = {}
    for ticker, bars in histories.items():
        if not bars.index.isin(sessions).all():
            raise ValueError(f"Calendar omits observed bars for {ticker}.")
        active = sessions[(sessions >= bars.index[0]) & (sessions <= bars.index[-1])]
        aligned[ticker] = bars.reindex(active.rename("session"))
    return aligned
