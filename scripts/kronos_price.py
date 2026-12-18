"""Adapt official Kronos checkpoints to the terminal-close benchmark."""

from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import yaml

from scripts.fetch_kronos import asset_paths
from scripts.run_kronos import forecast_paths

MODELS = ("kronos_mini_zero_shot", "kronos_mini_fine_tuned")


def terminal_prices(forecasts, rows, horizon):
    """Extract one terminal close from each aligned, upstream-averaged path."""
    predictions = []
    for path, endpoint in zip(forecasts, rows.label_end, strict=True):
        if len(path) != horizon or path.index[-1] != endpoint:
            raise ValueError("Kronos forecast and terminal target do not align.")
        predictions.append(float(path.close.iloc[-1]))
    result = np.asarray(predictions)
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("Kronos returned a nonpositive or nonfinite terminal close.")
    return result


class KronosPrice:
    """Load pinned assets once and initialize a fresh predictor for every fit."""

    def __init__(self, options):
        self.settings = yaml.safe_load(Path(options["inference_config"]).read_text(encoding="utf-8"))
        self.training = yaml.safe_load(Path(options["training_config"]).read_text(encoding="utf-8"))
        self.device = options["device"]
        self.source, self.model_path, tokenizer_path = asset_paths(self.settings)
        assets = [self.source / name for name in ("LICENSE", "model/__init__.py", "model/kronos.py", "model/module.py")]
        assets += [root / name for root in (self.model_path, tokenizer_path) for name in ("config.json", "model.safetensors")]
        self.hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in assets}
        sys.path.insert(0, str(self.source.resolve()))
        try:
            from model import Kronos, KronosPredictor, KronosTokenizer
            from model.kronos import calc_time_stamps
        finally:
            sys.path.pop(0)
        self.model_type = Kronos
        self.predictor_type = KronosPredictor
        self.time_stamps = calc_time_stamps
        self.tokenizer = KronosTokenizer.from_pretrained(
            str(tokenizer_path), local_files_only=True,
        ).to(self.device).eval().requires_grad_(False)

    def new_model(self):
        """Start from the original predictor weights."""
        return self.model_type.from_pretrained(
            str(self.model_path), local_files_only=True,
        ).to(self.device).eval()

    def fit(self, model, bars, train, inner, split, output, seed, lookback, horizon):
        """Fit on train-only tokens and select the checkpoint on inner validation."""
        import torch

        from src.training.kronos import fit_predictor, token_windows

        started = time.perf_counter()
        torch.manual_seed(seed)
        settings = {**self.training, "device": self.device, "seed": seed}
        validation_start = pd.Timestamp(split["validation_start"])
        outer_start = pd.Timestamp(split["test_start"])
        if (train.empty or inner.empty or not train.label_end.lt(validation_start).all()
                or not inner.decision_time.ge(validation_start).all()
                or not inner.label_end.lt(outer_start).all()):
            raise ValueError("Kronos training or inner validation crosses a fold boundary.")
        # A causal prefix can include the configured pre-training-period warm-up bars.
        left = bars.index[0]
        args = (lookback, horizon, self.settings["clip"], self.tokenizer,
                self.time_stamps, self.device, settings["batch_size"])
        training_tokens = token_windows(
            bars.loc[bars.index < validation_start], train, *args, (left, validation_start),
        )
        inner_tokens = token_windows(
            bars.loc[bars.index < outer_start], inner, *args, (left, outer_start),
        )
        history, epoch = fit_predictor(model, training_tokens, inner_tokens, settings, horizon)
        output.mkdir(parents=True, exist_ok=True)
        checkpoint = output / "predictor.pt"
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint)
        history.to_csv(output / "losses.csv", index=False)
        return {
            "best_epoch": epoch, "epochs_run": len(history), "inner_windows": len(inner),
            "best_validation_loss": float(history.loc[history.epoch.eq(epoch), "validation_loss"].item()),
            "training_seconds": time.perf_counter() - started,
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        }

    def forecast(self, model, bars, rows, lookback, horizon, seed):
        """Use the upstream path-mean forecast and score its terminal close."""
        import torch

        torch.manual_seed(seed)
        predictor = self.predictor_type(
            model.eval(), self.tokenizer, device=self.device,
            max_context=self.settings["max_context"], clip=self.settings["clip"],
        )
        paths = forecast_paths(predictor, bars, rows, lookback, horizon, self.settings)
        return terminal_prices(paths, rows, horizon)
