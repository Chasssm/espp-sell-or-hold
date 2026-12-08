"""Entry points for configurable multi-stock histories and chronological splits."""

from pathlib import Path

import pandas as pd

from src.data.market import align_sessions, load_daily_bars
from src.data.splits import split_examples as split_examples


def load_ohlcv(config: dict, *, refresh: bool = False, sessions: pd.DatetimeIndex | None = None) -> dict[str, pd.DataFrame]:
    """Load configured ticker groups using an explicit or observed session calendar."""
    if config["source"] != "yfinance" or config["interval"] != "1d":
        raise ValueError("This pipeline expects daily yfinance bars.")
    tickers = [ticker.strip().upper() for group in config["tickers"].values() for ticker in group]
    if not tickers or len(tickers) != len(set(tickers)):
        raise ValueError("Configure at least one ticker and list each ticker only once.")
    histories = {
        ticker: load_daily_bars(ticker, config["start_date"], config["end_date"], Path(config["cache_dir"]), refresh=refresh)
        for ticker in tickers
    }
    for ticker, first_session in config.get("listing_starts", {}).items():
        if ticker not in histories:
            raise ValueError(f"Unknown ticker in listing_starts: {ticker}")
        histories[ticker] = histories[ticker].loc[pd.Timestamp(first_session):]
        if histories[ticker].empty:
            raise ValueError(f"No bars for {ticker} after its configured listing start.")
    return align_sessions(histories, sessions)
