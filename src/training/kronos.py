"""Single-device adaptation of the official Kronos next-token objective."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def token_windows(bars, rows, lookback, horizon, clip, tokenizer, time_stamps, device, batch_size, bounds):
    """Tokenize bounded windows using statistics from their historical prefix."""
    values, stamps = [], []
    left, right = map(pd.Timestamp, bounds)
    for row in rows.itertuples():
        position = bars.index.get_loc(row.decision_time)
        start, stop = position - lookback + 1, position + horizon
        if (start < 0 or stop >= len(bars) or bars.index[start] < left
                or bars.index[stop] >= right or bars.index[stop] != row.label_end):
            raise ValueError("Token window crosses its assigned split or has inconsistent dates.")
        window = bars.iloc[start:stop + 1]
        price = window[["open", "high", "low", "close"]].to_numpy(dtype=np.float32)
        volume = window.volume.to_numpy(dtype=np.float32)
        amount = volume * price.mean(axis=1)
        raw = np.column_stack((price, volume, amount))
        prefix = raw[:lookback]
        values.append(np.clip((raw - prefix.mean(axis=0)) / (prefix.std(axis=0) + 1e-5), -clip, clip))
        stamps.append(time_stamps(pd.Series(window.index)).to_numpy(dtype=np.float32))
    if not values:
        raise ValueError("No token windows in the assigned split.")
    tokenizer.eval().requires_grad_(False)
    token_batches = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = torch.tensor(np.stack(values[start:start + batch_size]), device=device)
            token_batches.append(tuple(ids.cpu() for ids in tokenizer.encode(batch, half=True)))
    first, second = (torch.cat(parts) for parts in zip(*token_batches, strict=True))
    return TensorDataset(first, second, torch.tensor(np.stack(stamps)))


def next_token_loss(model, first, second, stamps, horizon):
    """Use the native dual-token loss on targets in the forecast suffix."""
    # Upstream shifts both streams by one bar. Its native teacher-forcing mode
    # conditions the fine token on the corresponding coarse target.
    inputs = first[:, :-1], second[:, :-1]
    targets = first[:, 1:], second[:, 1:]
    logits = model(*inputs, stamps[:, :-1], use_teacher_forcing=True, s1_targets=targets[0])
    loss, _, _ = model.head.compute_loss(
        logits[0][:, -horizon:], logits[1][:, -horizon:],
        targets[0][:, -horizon:], targets[1][:, -horizon:],
    )
    return loss


@torch.no_grad()
def validation_loss(model, batches, device, horizon):
    """Measure causal teacher-forced validation loss without dropout."""
    model.eval()
    # Upstream enables causal dependency attention only in training mode.
    # Keep that mask for shifted validation while disabling attention dropout.
    attention = model.dep_layer.cross_attn
    dropout = attention.attn_dropout_p
    attention.train()
    attention.attn_dropout_p = 0.0
    total = 0.0
    try:
        for batch in batches:
            loss = next_token_loss(model, *(value.to(device) for value in batch), horizon)
            total += loss.item() * len(batch[0])
    finally:
        attention.attn_dropout_p = dropout
        attention.eval()
    return total / len(batches.dataset)


def fit_predictor(model, training, validation, settings, horizon):
    """Update only the predictor, then restore its lowest-loss validation state."""
    device = torch.device(settings["device"])
    model.to(device).requires_grad_(True)
    seed = settings["seed"]
    training_loader = DataLoader(
        training, batch_size=settings["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(validation, batch_size=settings["batch_size"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    history, best_state = [], None
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        total = 0.0
        for batch in training_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model, *(value.to(device) for value in batch), horizon)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            total += loss.detach().item() * len(batch[0])
        train_loss = total / len(training)
        val_loss = validation_loss(model, validation_loader, device, horizon)
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("Non-finite Kronos objective.")
        history.append({"epoch": epoch, "training_loss": train_loss, "validation_loss": val_loss})
        print(f"Epoch {epoch}: train {train_loss:.5f}, validation {val_loss:.5f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best_epoch
