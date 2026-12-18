"""Price targets for regression models: the close `horizon_sessions` after each decision."""

import numpy as np
import pandas as pd


class PriceTarget:
    """Convert dollar price targets to a training scale and model outputs back to dollars.

    The label is the future close in dollars (`target_price`). MRVL traded between about $20
    and $120, and validation and test prices lie outside the training range, so networks
    trained on raw dollars would learn the price level of the training years. The target is
    therefore expressed relative to the close known at the decision, as a log ratio, and
    standardized with the training mean and spread. `to_price` reverses both steps, so every
    reported prediction is a dollar price.

    The training mean is added back to every forecast, so a network output of zero forecasts
    the training years' average 20-session move. Starting from no change instead was tested
    in walk-forward validation, for the untuned and the tuned LSTM. It lowered the average
    error but helped only in falling markets (better in 4 of 7 periods), so it was not adopted.
    """

    def fit(self, rows: pd.DataFrame) -> "PriceTarget":
        """Fit the standardization on training rows only."""
        values = self.log_ratio(rows)
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError("Expected at least two finite training targets.")
        self.mean_ = float(values.mean())
        self.scale_ = float(values.std())
        if self.scale_ <= 0:
            raise ValueError("Training targets have no spread.")
        return self

    @staticmethod
    def log_ratio(rows: pd.DataFrame) -> np.ndarray:
        """Return log(target_price / decision_close) for each row."""
        target, close = rows.target_price.to_numpy(float), rows.decision_close.to_numpy(float)
        if (target <= 0).any() or (close <= 0).any():
            raise ValueError("Prices must be positive.")
        return np.log(target / close)

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        """Return standardized training targets for the given rows."""
        return (self.log_ratio(rows) - self.mean_) / self.scale_

    def to_price(self, outputs: np.ndarray, decision_close: pd.Series | np.ndarray) -> np.ndarray:
        """Turn standardized model outputs into predicted dollar prices."""
        close = np.asarray(decision_close, dtype=float)
        if np.shape(outputs) != close.shape:
            raise ValueError("Expected one decision close per output.")
        return close * np.exp(np.asarray(outputs, dtype=float) * self.scale_ + self.mean_)
