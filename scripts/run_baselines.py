"""Compare MRVL models using training and validation snapshots only."""

import argparse
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.interfaces import load_ohlcv, snapshot_paths
from src.evaluation.decision_rules import decide, trailing_median_models
from src.evaluation.interfaces import classification_metrics, decision_metrics
from src.features.interfaces import prepare_splits
from src.features.windows import build_windows
from src.models.baselines import ConstantDecision, select_logistic
from src.training.neural import early_stopping_tickers


def save_figures(labels: pd.DataFrame, metrics: pd.DataFrame, figures: Path, phase: str) -> None:
    """Save label distributions and validation baseline comparisons."""
    counts = labels.groupby(["ticker", "split", "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[0, 1], fill_value=0).rename(columns={0: "Sell", 1: "Hold"})
    shares = counts.div(counts.sum(axis=1), axis=0)
    ax = shares.plot.bar(stacked=True, figsize=(12, 5), color=["#475569", "#0284c7"])
    ax.set(xlabel="Ticker and split", ylabel="Fraction of windows", ylim=(0, 1))
    ax.figure.savefig(figures / f"{phase}_label_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(ax.figure)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), layout="constrained")
    for ax, field, name in zip(axes, ["accuracy", "mean_excess_return"], ["Accuracy", "Mean excess return"]):
        table = metrics.pivot(index=["setting", "ticker"], columns="model", values=field)
        table.plot.bar(ax=ax, rot=20, legend=ax is axes[0])
        ax.set(xlabel="", ylabel=name)
    fig.savefig(figures / f"{phase}_baseline_comparison.png", dpi=200)
    plt.close(fig)


def train_neural_models(config, training, validation, scaler, output, checkpoints, tag=""):
    """Train both classifiers and save best weights, preprocessing, and loss curves.

    tag separates the files of several settings in one run, such as "_pooled"; the
    MRVL-only run has one setting and keeps the untagged names.
    """
    import torch

    from src.models.neural import CNN1D, MLP
    from src.training.neural import fit_classifier

    requested = config["device"]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    )
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed = config["seed"]
    sessions, features = training[0].shape[1:]
    constructors = {"mlp": lambda: MLP(sessions, features), "cnn1d": lambda: CNN1D(features)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    checkpoints.mkdir(parents=True, exist_ok=True)
    models, details, histories = {}, {}, []
    for ax, (name, construct) in zip(axes, constructors.items(), strict=True):
        torch.manual_seed(seed)
        model = construct()
        history, best_epoch = fit_classifier(
            model, training, validation, config["neural_training"], device, seed,
        )
        records = pd.DataFrame(history)
        histories.append(records.assign(model=name))
        records.plot(x="epoch", y=["train_loss", "validation_loss"], ax=ax)
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
        ax.set(title=name.upper(), xlabel="Epoch", ylabel="Binary cross-entropy")
        checkpoint = checkpoints / f"phase4{tag}_{name}.pt"
        torch.save({
            "architecture": name, "sessions": sessions, "features": config["features"]["names"],
            "model_state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
            "scaler_mean": torch.as_tensor(scaler.mean_), "scaler_scale": torch.as_tensor(scaler.scale_),
            "decision_threshold": config["evaluation"]["decision_threshold"], "best_epoch": best_epoch,
        }, checkpoint)
        models[name] = model
        details[name] = {
            "best_epoch": best_epoch, "epochs_run": len(history),
            "validation_loss": history[best_epoch - 1]["validation_loss"],
            "checkpoint": str(checkpoint),
        }
    fig.savefig(output / f"figures/phase4_loss_curves{tag}.png", dpi=200)
    plt.close(fig)
    pd.concat(histories, ignore_index=True).to_csv(output / f"metrics/phase4_losses{tag}.csv", index=False)
    return models, {"device": str(device), "torch_version": str(torch.__version__), "models": details}


def run(config: dict, output: Path, checkpoints: Path | None = None) -> None:
    """Fit and compare all baselines without creating primary test labels."""
    assumptions = config["backtest"]
    if (assumptions["cash_return"] != 0 or assumptions["transaction_costs"] != 0
            or assumptions["tax_treatment"] != "excluded"
            or assumptions["execution_timing"] != "next_open_or_horizon_close"):
        raise ValueError("Phase 3 supports next-open or horizon-close execution with zero carry, fees, and taxes.")
    data = config["data"]
    targets = data["tickers"]["targets"]
    tickers = {ticker for group in data["tickers"].values() for ticker in group}
    if checkpoints is not None and targets != ["MRVL"]:
        raise ValueError("Phase 4 expects MRVL as the only target; other groups may only add training peers.")
    phase = "phase4" if checkpoints is not None else "phase3"
    for directory in ("metrics", "predictions", "figures"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    training_details = {}
    snapshots = [path for _, path in sorted(snapshot_paths(data).items())]  # tickers and context series
    missing = [str(path) for path in snapshots if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing cached snapshots. Run scripts.market_data first: {missing}")
    manifest = {str(path): sha256(path.read_bytes()).hexdigest() for path in snapshots}
    cutoff = pd.Timestamp(config["split"]["test_start"])
    histories = {
        ticker: bars.loc[bars.index < cutoff]
        for ticker, bars in load_ohlcv(data).items()
    }
    pooled, pooled_scaler = prepare_splits(histories, config)
    label_rows = pd.concat([
        pooled[split][1].assign(split=split) for split in ("train", "validation")
    ], ignore_index=True)
    summaries = label_rows.groupby(["ticker", "split"]).agg(
        samples=("label", "size"), hold=("label", "sum"),
        hold_fraction=("label", "mean"), mean_excess_return=("excess_return", "mean"),
    ).reset_index()
    summaries["sell"] = summaries.samples - summaries.hold

    settings = [("within", {ticker}, [ticker]) for ticker in targets]
    if len(tickers) > 1:
        settings.append(("pooled", tickers, targets))
        settings.extend(("held_out", tickers - {ticker}, [ticker]) for ticker in targets)
    metrics, predictions = [], []
    evaluation = config["evaluation"]
    threshold = evaluation["decision_threshold"]
    trailing = trailing_median_models(evaluation)
    if not trailing <= {"mlp", "cnn1d"}:
        raise ValueError("The trailing-median rule applies only to the neural models.")
    if checkpoints is None:
        trailing = set()  # Without --with-neural there are no neural models to apply it to.
    for setting, fitting_tickers, scored_tickers in settings:
        splits, scaler = (pooled, pooled_scaler) if fitting_tickers == tickers else prepare_splits(
            histories, config, train_tickers=fitting_tickers,
            include_all_validation=True,
        )
        train_x, train = splits["train"]
        val_x, val = splits["validation"]
        select = val.ticker.isin(fitting_tickers).to_numpy()
        logistic, chosen_c = select_logistic(
            train_x, train.label, val_x[select], val.loc[select, "label"],
            config["baselines"]["regularization_c"], config["seed"],
        )
        models = {
            "immediate_sell": ConstantDecision(False),
            "buy_and_hold": ConstantDecision(True),
            "logistic_regression": logistic,
        }
        if checkpoints is not None:
            # Peers only add training windows; see early_stopping_tickers for the stopping set.
            stop = val.ticker.isin(early_stopping_tickers(fitting_tickers, set(scored_tickers))).to_numpy()
            tag = "" if len(settings) == 1 else f"_{setting}"
            neural, details = train_neural_models(
                config, (train_x, train.label.to_numpy()), (val_x[stop], val.loc[stop, "label"].to_numpy()),
                scaler, output, checkpoints, tag,
            )
            models.update(neural)
            if len(settings) == 1:
                training_details = details
            else:
                training_details.setdefault("device", details["device"])
                training_details.setdefault("torch_version", details["torch_version"])
                training_details.setdefault("models", {}).update(
                    {f"{setting}_{name}": record for name, record in details["models"].items()})
        for ticker in scored_tickers:
            mask = val.ticker.eq(ticker).to_numpy()
            rows = val.loc[mask].reset_index(drop=True)
            if rows.empty:
                raise ValueError(f"No validation windows for {setting} {ticker}.")
            if trailing:
                # Every earlier window of this ticker, scaled like the training windows.
                ref_x, ref_rows = build_windows(
                    ticker, histories[ticker], config["features"], config["labels"]["horizon_sessions"],
                )
                ref_x = scaler.transform(ref_x.reshape(-1, ref_x.shape[-1])).reshape(ref_x.shape)
            for name, model in models.items():
                score = pd.Series(model.predict_scores(val_x[mask]), index=rows.index)
                reference = (
                    pd.Series(model.predict_scores(ref_x), index=pd.DatetimeIndex(ref_rows.decision_time))
                    if name in trailing else None
                )
                predicted = decide(name, score, rows.decision_time, evaluation, reference)
                excess = np.where(predicted.eq(1), rows.excess_return, 0.0)
                metrics.append({
                    "setting": setting, "ticker": ticker, "model": name, "samples": len(rows),
                    "selected_c": chosen_c if name == "logistic_regression" else None,
                    **(decision_metrics(rows.label, predicted, score) if name in trailing
                       else classification_metrics(rows.label, score, threshold)),
                    "mean_excess_return": excess.mean(),
                })
                predictions.append(rows.assign(
                    setting=setting, model=name, hold_probability=score,
                    prediction=predicted, strategy_excess_return=excess,
                ))
    metrics = pd.DataFrame(metrics)
    summaries.to_csv(output / f"metrics/{phase}_labels.csv", index=False)
    metrics.to_csv(output / f"metrics/{phase}_baselines.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / f"predictions/{phase}_validation.csv", index=False)
    (output / f"metrics/{phase}_manifest.yaml").write_text(
        yaml.safe_dump({"config": config, "snapshot_sha256": manifest, **training_details}), encoding="utf-8",
    )
    save_figures(label_rows, metrics, output / "figures", phase)
    print(summaries.to_string(index=False))
    print(metrics.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--with-neural", action="store_true")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.output, args.checkpoints if args.with_neural else None)


if __name__ == "__main__":
    main()
