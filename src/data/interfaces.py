"""Entry points for configurable multi-stock histories and chronological splits."""

from pathlib import Path

import pandas as pd

from src.data.market import align_sessions, load_daily_bars
from src.data.splits import split_examples as split_examples


def _require_text(symbols) -> None:
    """Reject symbols YAML parsed as something else, such as an unquoted ON (read as True)."""
    wrong = [symbol for symbol in symbols if not isinstance(symbol, str)]
    if wrong:
        raise ValueError(f"Ticker symbols must be text; quote them in the YAML (for example 'ON'): {wrong}")


def snapshot_paths(config: dict) -> dict[str, Path]:
    """Return the cache file of every configured ticker and context series, keyed by symbol."""
    symbols = [ticker for group in config["tickers"].values() for ticker in group]
    symbols += list(config.get("context", {}).values())
    _require_text([*symbols, *config.get("snapshot_sha256", {})])
    return {
        symbol.strip().upper(): Path(config["cache_dir"]) / f"v1_{symbol.strip().upper()}_{config['start_date']}_{config['end_date']}.csv"
        for symbol in symbols
    }


def load_ohlcv(config: dict, *, refresh: bool = False, sessions: pd.DatetimeIndex | None = None) -> dict[str, pd.DataFrame]:
    """Load configured ticker groups using an explicit or observed session calendar.

    Optional data.context maps a name to a market series, e.g. {vix: ^VIX}. Each series is
    downloaded and verified like a ticker, but it is never a training ticker: its close is
    joined to every ticker history as the column <name>_close. A session the series lacks
    takes its last earlier close, so the column never uses later information.
    """
    if config["source"] != "yfinance" or config["interval"] != "1d":
        raise ValueError("This pipeline expects daily yfinance bars.")
    _require_text([*(t for group in config["tickers"].values() for t in group),
                   *config.get("context", {}).values(), *config.get("snapshot_sha256", {})])
    tickers = [ticker.strip().upper() for group in config["tickers"].values() for ticker in group]
    if not tickers or len(tickers) != len(set(tickers)):
        raise ValueError("Configure at least one ticker and list each ticker only once.")
    context = {name: symbol.strip().upper() for name, symbol in config.get("context", {}).items()}
    if set(context.values()) & set(tickers) or len(set(context.values())) != len(context):
        raise ValueError("A context series must be listed once and must not also be a ticker.")
    expected = {ticker.strip().upper(): digest for ticker, digest in config.get("snapshot_sha256", {}).items()}
    if not set(expected).issubset([*tickers, *context.values()]):
        raise ValueError(f"Unknown ticker in snapshot_sha256: {sorted(set(expected) - set(tickers) - set(context.values()))}")
    histories = {
        ticker: load_daily_bars(
            ticker, config["start_date"], config["end_date"], Path(config["cache_dir"]),
            refresh=refresh, expected_sha256=expected.get(ticker),
        )
        for ticker in tickers
    }
    for ticker, first_session in config.get("listing_starts", {}).items():
        if ticker not in histories:
            raise ValueError(f"Unknown ticker in listing_starts: {ticker}")
        histories[ticker] = histories[ticker].loc[pd.Timestamp(first_session):]
        if histories[ticker].empty:
            raise ValueError(f"No bars for {ticker} after its configured listing start.")
    histories = align_sessions(histories, sessions)
    for name, symbol in context.items():
        series = load_daily_bars(
            symbol, config["start_date"], config["end_date"], Path(config["cache_dir"]),
            refresh=refresh, expected_sha256=expected.get(symbol),
        )["close"].dropna()
        for ticker, bars in histories.items():
            # Same-day close, else the last earlier close; never a later one.
            histories[ticker] = bars.assign(**{f"{name}_close": series.reindex(bars.index, method="ffill")})
    return histories
