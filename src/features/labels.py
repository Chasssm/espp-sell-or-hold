"""Terminal excess-return outcomes and price targets for split-normalized Yahoo histories."""

import numpy as np
import pandas as pd


def build_labels(bars: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compare next-open sale with horizon-close sale, per normalized share."""
    horizon = config["horizon_sessions"]
    threshold = config.get("threshold", 0.0)
    if type(horizon) is not int or horizon < 1 or not np.isfinite(threshold):
        raise ValueError("Expected a positive integer horizon and a finite threshold.")
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Expected ordered unique trading sessions.")

    sessions = bars.index.to_series()
    execution_open = bars.open.shift(-1)
    execution_dividend = bars.dividends.shift(-1)
    # Both strategies owned the share before the execution session's open.
    sell_wealth = execution_open + execution_dividend
    # Yahoo prices and dividends are already on a split-normalized share basis.
    future_dividends = bars.dividends.rolling(horizon).sum().shift(-horizon)
    hold_wealth = bars.close.shift(-horizon) + future_dividends
    complete = bars[["open", "close", "dividends", "stock_splits"]].notna().all(axis=1)
    complete_window = complete.rolling(horizon + 1).sum().shift(-horizon).eq(horizon + 1)
    outcome = pd.DataFrame({
        "execution_date": sessions.shift(-1),
        "label_end": sessions.shift(-horizon),
        # Price target for regression models: the close at label_end, and the close known
        # when the decision is made. Both are on Yahoo's split-normalized share basis.
        "decision_close": bars.close,
        "target_price": bars.close.shift(-horizon),
        "sell_wealth": sell_wealth,
        "hold_wealth": hold_wealth,
        "excess_return": hold_wealth / sell_wealth - 1,
    })
    outcome = outcome.loc[complete_window & sell_wealth.gt(0) & hold_wealth.gt(0)].copy()
    outcome["label"] = outcome.excess_return.gt(threshold).astype(int)
    return outcome
