"""Download and cache validated daily bars by ticker and request range."""

from collections.abc import Callable
from datetime import date, datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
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


def snapshot_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a snapshot file's exact bytes."""
    return sha256(Path(path).read_bytes()).hexdigest()


def _check_snapshot(path: Path, ticker: str, expected: str | None) -> str:
    """Return the file digest, raising if it differs from the configured digest."""
    digest = snapshot_sha256(path)
    if expected is not None and digest != expected.strip().lower():
        raise ValueError(
            f"{ticker} snapshot {path.name} has SHA-256 {digest}, but the config expects {expected}. "
            "The provider may have revised its history. Use the shared snapshot file for this run, "
            "or update data.snapshot_sha256 deliberately for a new experiment."
        )
    return digest


def load_daily_bars(
    ticker: str, start: str, end: str, cache_dir: Path, *, refresh: bool = False,
    expected_sha256: str | None = None,
    fetch: Callable[[str, str, str], pd.DataFrame] = _yahoo_history,
) -> pd.DataFrame:
    """Return daily bars for [start, end), reusing and optionally verifying the exact snapshot."""
    ticker = ticker.strip().upper()
    start, end = date.fromisoformat(start).isoformat(), date.fromisoformat(end).isoformat()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.^=\-]{0,31}", ticker) or start >= end:
        raise ValueError("Invalid ticker or date range.")
    cache = Path(cache_dir) / f"v1_{ticker}_{start}_{end}.csv"
    cached = cache.is_file() and not refresh
    if cached:
        _check_snapshot(cache, ticker, expected_sha256)
    source = pd.read_csv(cache, index_col="session", parse_dates=["session"]) if cached else fetch(ticker, start, end)
    bars = validate_bars(source)
    if bars.index[0] < pd.Timestamp(start) or bars.index[-1] >= pd.Timestamp(end):
        raise ValueError("Provider returned bars outside the requested range.")
    if not cached:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=cache.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            # A fixed line ending keeps the digest identical across operating systems.
            bars.to_csv(temporary, lineterminator="\n")
            # A download that contradicts the configured digest never replaces the cache.
            digest = _check_snapshot(temporary, ticker, expected_sha256)
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
        _write_provenance(cache, ticker, start, end, digest, len(bars), fetch)
    return bars


def _write_provenance(
    cache: Path, ticker: str, start: str, end: str, digest: str, rows: int, fetch: Callable,
) -> None:
    """Record when and how a snapshot was downloaded, next to the snapshot."""
    if fetch is _yahoo_history:
        source = "yfinance"
        try:
            source_version = version("yfinance")
        except PackageNotFoundError:
            source_version = None
    else:
        source, source_version = getattr(fetch, "__name__", "custom"), None
    record = {
        "ticker": ticker, "start": start, "end_exclusive": end, "rows": rows,
        "source": source, "source_version": source_version,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot": cache.name, "sha256": digest,
    }
    cache.with_suffix(".provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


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
