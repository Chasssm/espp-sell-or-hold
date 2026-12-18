"""Train window classifiers or regressors and restore the lowest validation loss."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.neural import WindowClassifier


def fit_classifier(
    model: WindowClassifier,
    training: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    settings: dict,
    device: torch.device,
    seed: int,
    loss_fn: nn.Module | None = None,
) -> tuple[list[dict], int]:
    """Fit on training batches and stop after consecutive non-improving epochs.

    The loss defaults to binary cross-entropy on HOLD labels. Regression models pass a
    loss such as nn.MSELoss() and standardized price targets instead.
    """
    model.to(device)
    train_data = TensorDataset(*(torch.tensor(value, dtype=torch.float32) for value in training))
    train_loader = DataLoader(
        train_data, batch_size=settings["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_x, val_y = (
        torch.tensor(value, dtype=torch.float32, device=device) for value in validation
    )
    loss_fn = nn.BCEWithLogitsLoss() if loss_fn is None else loss_fn
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    history = []
    best_state = None
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for windows, labels in train_loader:
            windows, labels = windows.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(windows), labels)
            loss.backward()
            if settings.get("gradient_clip"):
                # Rescale the whole gradient when its norm exceeds the cap; standard for
                # recurrent networks, whose gradients can occasionally blow up.
                nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            total_loss += loss.detach() * len(labels)
        model.eval()
        with torch.inference_mode():
            validation_loss = loss_fn(model(val_x), val_y).item()
        history.append({
            "epoch": epoch, "train_loss": total_loss.item() / len(train_data),
            "validation_loss": validation_loss,
        })
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= settings["patience"]:
            break
    if best_state is None:
        raise ValueError("Training did not produce a finite validation loss.")
    model.load_state_dict(best_state)
    return history, best_epoch
