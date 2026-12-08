"""Constant and logistic sell-or-hold models with a shared scoring interface."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


class ConstantDecision:
    """Return the same HOLD probability for every input window."""

    def __init__(self, hold: bool):
        self.hold = hold

    def predict_scores(self, inputs: np.ndarray) -> np.ndarray:
        """Return one score per input."""
        return np.full(len(inputs), float(self.hold))


class LogisticDecision:
    """Fit logistic regression on flattened, standardized windows."""

    def __init__(self, regularization_c: float, seed: int):
        self.model = LogisticRegression(C=regularization_c, random_state=seed, max_iter=2000)

    def fit(self, inputs: np.ndarray, labels: np.ndarray) -> None:
        """Fit using only the caller's training rows."""
        self.model.fit(inputs.reshape(len(inputs), -1), labels)

    def predict_scores(self, inputs: np.ndarray) -> np.ndarray:
        """Return HOLD probabilities."""
        return self.model.predict_proba(inputs.reshape(len(inputs), -1))[:, 1]


def select_logistic(train_x, train_y, selection_x, selection_y, candidates, seed):
    """Select C by validation ROC-AUC, with ties resolved by input order."""
    if not candidates or len(np.unique(train_y)) != 2 or len(np.unique(selection_y)) != 2:
        raise ValueError("Logistic selection requires candidate C values and both classes in each fit split.")
    best = None
    for c in candidates:
        model = LogisticDecision(c, seed)
        model.fit(train_x, train_y)
        auc = roc_auc_score(selection_y, model.predict_scores(selection_x))
        if best is None or auc > best[0]:
            best = (auc, c, model)
    return best[2], best[1]
