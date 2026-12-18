"""Train price-forecasting models on one ticker (MRVL by default) and compare them on the validation period only.

The label is the close `horizon_sessions` after each decision, in dollars. Each model
forecasts that price, and the HOLD/SELL decision follows from the forecast (see
src/evaluation/price.py). The test period is cut off before any window is built.
"""

import argparse
import platform
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.interfaces import load_ohlcv, snapshot_paths
from src.evaluation.price import price_metrics
from src.features.interfaces import prepare_splits
from src.features.targets import PriceTarget
from src.models.price import DriftPrice, RandomWalkPrice, select_ridge

NEURAL = ("mlp", "cnn1d", "lstm")


def build_network(name: str, sessions: int, features: int, architectures: dict):
    """Construct one of the window networks with a single regression output."""
    from src.models.neural import CNN1D, LSTM, MLP

    constructors = {
        "mlp": lambda: MLP(sessions, features),
        "cnn1d": lambda: CNN1D(features),
        "lstm": lambda: LSTM(features, **architectures["lstm"]),
    }
    if name not in constructors:
        raise ValueError(f"Unknown network: {name}")
    return constructors[name]()


def training_settings(config: dict, name: str) -> dict:
    """Shared neural_training settings with any per_model replacements for this network."""
    shared = {key: value for key, value in config["neural_training"].items() if key != "per_model"}
    return {**shared, **config["neural_training"].get("per_model", {}).get(name, {})}


def train_networks(config, names, train, validation, checkpoints):
    """Train each network once per seed; return its fitted models and training records."""
    import torch
    from torch import nn

    from src.training.neural import fit_classifier

    settings = config["neural_training"]
    if settings.get("loss") != "mse":
        raise ValueError("Only the mse loss is configured for price targets.")
    requested = config["device"]
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sessions, features = train[0].shape[1:]
    checkpoints.mkdir(parents=True, exist_ok=True)
    fitted, records, losses = {}, [], []
    for name in names:
        for seed in settings["seeds"]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = build_network(name, sessions, features, config.get("architectures", {}))
            history, best_epoch = fit_classifier(
                model, train, validation, training_settings(config, name), device, seed, nn.MSELoss(),
            )
            checkpoint = checkpoints / f"price_{name}_seed{seed}.pt"
            torch.save({
                "architecture": name, "seed": seed, "sessions": sessions,
                "features": config["features"]["names"], "target": "price",
                "architecture_settings": config.get("architectures", {}).get(name, {}),
                "training_settings": training_settings(config, name),
                "model_state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                "best_epoch": best_epoch,
            }, checkpoint)
            fitted[(name, seed)] = model
            losses.append(pd.DataFrame(history).assign(model=name, seed=seed))
            records.append({
                "model": name, "seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
                "validation_loss": history[best_epoch - 1]["validation_loss"],
                "parameters": sum(p.numel() for p in model.parameters()), "checkpoint": str(checkpoint),
            })
    runtime = {"device": str(device), "torch_version": str(torch.__version__)}
    return fitted, records, pd.concat(losses, ignore_index=True), runtime


def run(config: dict, output: Path, checkpoints: Path) -> pd.DataFrame:
    """Fit every configured price model and write validation metrics and predictions."""
    import sklearn

    if config["labels"].get("target") != "price":
        raise ValueError("This script needs labels.target: price.")
    data = config["data"]
    if len(data["tickers"].get("targets", [])) != 1 or set(data["tickers"]) != {"targets"}:
        raise ValueError("Price models are trained on one target ticker alone.")
    snapshots = [path for _, path in sorted(snapshot_paths(data).items())]
    missing = [str(path) for path in snapshots if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing cached snapshots. Run scripts.market_data first: {missing}")
    manifest = {str(path): sha256(path.read_bytes()).hexdigest() for path in snapshots}
    cutoff = pd.Timestamp(config["split"]["test_start"])
    histories = {ticker: bars.loc[bars.index < cutoff] for ticker, bars in load_ohlcv(data).items()}
    splits, _ = prepare_splits(histories, config)
    train_x, train = splits["train"]
    val_x, val = splits["validation"]
    target = PriceTarget().fit(train)  # Training rows only.
    train_y, val_y = target.transform(train), target.transform(val)

    names = config["price_models"]
    models, details = {}, {}
    if "random_walk" in names:
        models["random_walk", None] = RandomWalkPrice(target)
    if "drift" in names:
        models["drift", None] = DriftPrice()
    if "ridge" in names:
        ridge, alpha = select_ridge(train_x, train_y, val_x, val_y, config["baselines"]["ridge_alpha"])
        models["ridge", None] = ridge
        details["ridge_alpha"] = alpha
    networks = [name for name in names if name in NEURAL]
    unknown = set(names) - {"random_walk", "drift", "ridge", *NEURAL}
    if unknown:
        raise ValueError(f"Unknown price models: {sorted(unknown)}")
    for directory in ("metrics", "predictions"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    runtime = {}
    if networks:
        fitted, records, losses, runtime = train_networks(
            config, networks, (train_x, train_y), (val_x, val_y), checkpoints,
        )
        models.update(fitted)
        details["networks"] = records
        losses.to_csv(output / "metrics/price_losses.csv", index=False)

    margin = config["evaluation"]["price_margin"]
    rows, predictions = [], []
    for (name, seed), model in models.items():
        predicted = target.to_price(model.predict_outputs(val_x), val.decision_close)
        rows.append({"model": name, "seed": seed, "samples": len(val), **price_metrics(val, predicted, margin)})
        predictions.append(val.assign(model=name, seed=seed, predicted_price=predicted))
    metrics = pd.DataFrame(rows)
    summary = metrics.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = [f"{field}_{stat}" for field, stat in summary.columns]
    metrics.to_csv(output / "metrics/price_validation.csv", index=False)
    summary.reset_index().to_csv(output / "metrics/price_validation_summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions/price_validation.csv", index=False)
    (output / "metrics/price_manifest.yaml").write_text(yaml.safe_dump({
        "config": config, "snapshot_sha256": manifest,
        "target_log_ratio_mean": target.mean_, "target_log_ratio_scale": target.scale_,
        "train_windows": len(train), "validation_windows": len(val),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "pandas_version": pd.__version__, "sklearn_version": sklearn.__version__,
        **runtime, **details,
    }, sort_keys=False), encoding="utf-8")
    columns = ["price_mae", "price_rmse", "price_mape", "direction_accuracy", "roc_auc",
               "hold_rate", "mean_excess_return"]
    print(summary[[f"{c}_mean" for c in columns]].round(4).to_string())
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_price.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/local/price"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/price"))
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.output, args.checkpoints)


if __name__ == "__main__":
    main()
