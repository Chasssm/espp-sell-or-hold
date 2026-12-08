"""Interface for comparing ESPP strategies."""

from typing import Any

import pandas as pd


def compare_strategies(
    bars: pd.DataFrame, signals: pd.Series, config: dict[str, Any]
) -> pd.DataFrame:
    """Return cumulative return, Sharpe ratio, and drawdown by strategy."""
    # TODO: Align execution to decision times and simulate all three strategies.
    raise NotImplementedError
