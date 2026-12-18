"""Price-forecasting baselines that share the networks' standardized-output interface."""

import numpy as np
from sklearn.linear_model import Ridge

from src.features.targets import PriceTarget


class RandomWalkPrice:
    """Predict that the price stays at the decision close: the standard naive forecast."""

    def __init__(self, target: PriceTarget):
        self.output = -target.mean_ / target.scale_  # log ratio 0 on the standardized scale

    def predict_outputs(self, inputs: np.ndarray) -> np.ndarray:
        """Return one standardized output per window."""
        return np.full(len(inputs), self.output)


class DriftPrice:
    """Predict the training years' average 20-session log change for every window."""

    def predict_outputs(self, inputs: np.ndarray) -> np.ndarray:
        """Return the standardized training mean, which is zero."""
        return np.zeros(len(inputs))


class RidgePrice:
    """Linear regression with an L2 penalty on flattened, standardized windows."""

    def __init__(self, alpha: float):
        self.model = Ridge(alpha=alpha)

    def fit(self, inputs: np.ndarray, targets: np.ndarray) -> "RidgePrice":
        """Fit using only the caller's training rows."""
        self.model.fit(inputs.reshape(len(inputs), -1), targets)
        return self

    def predict_outputs(self, inputs: np.ndarray) -> np.ndarray:
        """Return standardized price-target predictions."""
        return self.model.predict(inputs.reshape(len(inputs), -1))


def select_ridge(train_x, train_y, selection_x, selection_y, alphas) -> tuple[RidgePrice, float]:
    """Select the penalty by validation mean squared error, with ties resolved by input order."""
    if not alphas:
        raise ValueError("Provide at least one ridge penalty.")
    best = None
    for alpha in alphas:
        model = RidgePrice(alpha).fit(train_x, train_y)
        error = float(np.mean((model.predict_outputs(selection_x) - selection_y) ** 2))
        if best is None or error < best[0]:
            best = (error, alpha, model)
    return best[2], best[1]
