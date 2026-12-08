"""Evaluate the pinned Kronos-mini checkpoint on the Phase 4 MRVL validation set."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml

from scripts.fetch_kronos import asset_paths
from src.data.interfaces import load_ohlcv
from src.evaluation.interfaces import decision_metrics
from src.features.interfaces import prepare_splits
from src.models.kronos import forecast_inputs, predicted_excess_return


def train_predictor(model, tokenizer, bars, splits, config, settings, training, output, time_stamps):
    """Fit on purged MRVL training windows and save the selected predictor."""
    from src.training.kronos import fit_predictor, token_windows

    dates = config["split"]
    device = training["device"]
    torch.manual_seed(training["seed"])
    tokenizer.to(device)
    arguments = (
        config["features"]["lookback_sessions"], config["labels"]["horizon_sessions"],
        settings["clip"], tokenizer, time_stamps, device, training["batch_size"],
    )
    train_bars = bars.loc[(bars.index >= dates["train_start"]) & (bars.index < dates["validation_start"])]
    train = token_windows(train_bars, splits["train"][1], *arguments,
                          (dates["train_start"], dates["validation_start"]))
    # Validation may use an observed training prefix as warm-up. Its objective
    # scores only the suffix after a validation decision.
    validation = token_windows(bars, splits["validation"][1], *arguments,
                               (dates["train_start"], dates["test_start"]))
    history, best_epoch = fit_predictor(model, train, validation, training, arguments[1])
    checkpoint = Path(training["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, checkpoint)
    history.to_csv(output / "metrics/phase6_losses.csv", index=False)
    axis = history.plot(x="epoch", y=["training_loss", "validation_loss"], figsize=(8, 4))
    axis.axvline(best_epoch, linestyle="--", color="gray", label="Selected epoch")
    axis.set(xlabel="Epoch", ylabel="Mean dual-token cross-entropy")
    axis.legend()
    axis.figure.savefig(output / "figures/phase6_kronos_losses.png", dpi=200, bbox_inches="tight")
    plt.close(axis.figure)
    return {
        "training": training, "training_windows": len(train), "validation_windows": len(validation),
        "best_epoch": best_epoch, "epochs_run": len(history),
        "best_validation_loss": float(history.loc[history.epoch == best_epoch, "validation_loss"].iloc[0]),
        "fine_tuned_checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    }


def forecast_paths(predictor, bars, rows, lookback, horizon, settings):
    """Forecast aligned windows using historical bars and future session dates."""
    inputs = [forecast_inputs(bars, decision, lookback, horizon) for decision in rows.decision_time]
    for (_, _, future), row in zip(inputs, rows.itertuples(), strict=True):
        if future.iloc[0] != row.execution_date or future.iloc[-1] != row.label_end:
            raise ValueError("Forecast calendar does not align with the realized label.")
    forecasts = []
    batch_size = settings["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            history, dates, future = zip(*inputs[start:start + batch_size], strict=True)
            forecasts.extend(predictor.predict_batch(
                history, dates, future, pred_len=horizon, T=settings["temperature"],
                top_k=settings["top_k"], top_p=settings["top_p"],
                sample_count=settings["sample_count"], verbose=False,
            ))
    return forecasts


def run(settings: dict, output: Path, training: dict | None = None) -> None:
    """Forecast first, then compare to the unchanged Phase 4 outcomes."""
    metrics_dir = output / "metrics"
    phase = "phase6" if training is not None else "phase5"
    model_name = "kronos_mini_fine_tuned" if training is not None else "kronos_mini_zero_shot"
    training_details = {}
    if training is not None:
        baseline = yaml.safe_load((metrics_dir / "phase5_manifest.yaml").read_text(encoding="utf-8"))
        if settings != baseline["settings"]:
            raise ValueError("Fine-tuned inference must use the Phase 5 settings.")
    predictions_dir = output / "predictions"
    figures_dir = output / "figures"
    previous = yaml.safe_load((metrics_dir / "phase4_manifest.yaml").read_text(encoding="utf-8"))
    config = previous["config"]
    if config["data"]["tickers"] != {"targets": ["MRVL"]}:
        raise ValueError("Phase 5 requires the MRVL-only Phase 4 run.")
    snapshot_hashes = {
        name: sha256(Path(name).read_bytes()).hexdigest() for name in previous["snapshot_sha256"]
    }
    if snapshot_hashes != previous["snapshot_sha256"]:
        raise ValueError("The local snapshot differs from the Phase 4 run.")
    cutoff = pd.Timestamp(config["split"]["test_start"])
    bars = load_ohlcv(config["data"])["MRVL"].loc[lambda frame: frame.index < cutoff]
    splits, _ = prepare_splits({"MRVL": bars}, config)
    rows = splits["validation"][1].copy()
    reference = pd.read_csv(
        predictions_dir / "phase4_validation.csv",
        parse_dates=["decision_time", "execution_date", "label_end"],
    ).loc[lambda frame: frame.model.eq("immediate_sell")].reset_index(drop=True)
    columns = ["ticker", "decision_time", "execution_date", "label_end", "label", "excess_return"]
    pd.testing.assert_frame_equal(rows[columns], reference[columns], check_dtype=False)
    if len(rows) != 145:
        raise ValueError("Expected the 145 Phase 4 MRVL validation samples.")

    source, model_path, tokenizer_path = asset_paths(settings)
    sys.path.insert(0, str(source.resolve()))
    try:
        from model import Kronos, KronosPredictor, KronosTokenizer
        from model.kronos import calc_time_stamps
    finally:
        sys.path.pop(0)
    requested = settings["device"]
    device = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    torch.manual_seed(settings["seed"])
    model = Kronos.from_pretrained(str(model_path), local_files_only=True).eval()
    tokenizer = KronosTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True).eval()
    if training is not None:
        for name, digest in baseline["asset_sha256"].items():
            if sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Phase 5 asset changed: {name}")
        training_details = train_predictor(
            model, tokenizer, bars, splits, config, settings, training, output, calc_time_stamps,
        )
    torch.manual_seed(settings["seed"])
    predictor = KronosPredictor(model.eval(), tokenizer.eval(), device=device, max_context=settings["max_context"], clip=settings["clip"])

    lookback = config["features"]["lookback_sessions"]
    horizon = config["labels"]["horizon_sessions"]
    forecasts = forecast_paths(predictor, bars, rows, lookback, horizon, settings)
    score = pd.Series([predicted_excess_return(frame) for frame in forecasts], index=rows.index)
    decisions = score.gt(0).astype(int)
    rows = rows.assign(
        setting="within", model=model_name,
        predicted_next_open=[frame.open.iloc[0] for frame in forecasts],
        predicted_final_close=[frame.close.iloc[-1] for frame in forecasts],
        predicted_excess_return=score, prediction=decisions,
        strategy_excess_return=rows.excess_return.where(decisions.eq(1), 0.0),
    )
    baseline_file = "phase5_comparison.csv" if training is not None else "phase4_baselines.csv"
    baseline_count = 6 if training is not None else 5
    metrics = pd.read_csv(metrics_dir / baseline_file)
    if len(metrics) != baseline_count or not metrics.ticker.eq("MRVL").all() or not metrics.samples.eq(len(rows)).all():
        raise ValueError("Expected all preceding MRVL comparison rows on the same sample count.")
    comparison = pd.concat([metrics, pd.DataFrame([{
        "setting": "within", "ticker": "MRVL", "model": model_name,
        "samples": len(rows), "selected_c": float("nan"),
        **decision_metrics(rows.label, decisions, score),
        "mean_excess_return": rows.strategy_excess_return.mean(),
    }])], ignore_index=True)
    comparison.to_csv(metrics_dir / f"{phase}_comparison.csv", index=False)
    rows.to_csv(predictions_dir / f"{phase}_kronos_validation.csv", index=False)

    example = forecasts[0]
    example_dates = pd.DatetimeIndex(example.index)
    example_table = pd.DataFrame({
        "predicted_open": example.open.to_numpy(), "predicted_close": example.close.to_numpy(),
        "actual_open": bars.loc[example_dates, "open"].to_numpy(),
        "actual_close": bars.loc[example_dates, "close"].to_numpy(),
    }, index=example_dates.rename("session"))
    plot_values = example_table[["predicted_close", "actual_close"]].rename(columns={
        "predicted_close": "Predicted close", "actual_close": "Actual close",
    })
    if training is not None:
        zero_shot = pd.read_csv(predictions_dir / "phase5_kronos_example.csv", index_col="session", parse_dates=True)
        pd.testing.assert_index_equal(example_table.index, zero_shot.index)
        example_table["zero_shot_close"] = zero_shot.predicted_close
        plot_values = plot_values.rename(columns={"Predicted close": "Fine-tuned close"})
        plot_values["Zero-shot close"] = zero_shot.predicted_close
    example_table.to_csv(predictions_dir / f"{phase}_kronos_example.csv")
    ax = plot_values.plot(figsize=(9, 4))
    ax.set(title=f"MRVL 20-session forecast as of {rows.decision_time.iloc[0].date()}", xlabel="Trading session", ylabel="Price (USD)")
    ax.figure.savefig(figures_dir / f"{phase}_kronos_example.png", dpi=200, bbox_inches="tight")
    plt.close(ax.figure)
    assets = [source / "LICENSE", *sorted((source / "model").glob("*.py"))]
    for path in (model_path, tokenizer_path):
        assets.extend(path / name for name in ("config.json", "model.safetensors"))
    manifest = {
        **training_details, "settings": settings, "device": device, "lookback_sessions": lookback, "horizon_sessions": horizon,
        "packages": {name: version(name) for name in ("torch", "einops", "huggingface-hub", "safetensors", "tqdm")},
        "snapshot_sha256": snapshot_hashes,
        "asset_sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in assets},
        "validation_first_decision": str(rows.decision_time.min().date()),
        "validation_last_decision": str(rows.decision_time.max().date()),
        "public_weight_release": "2025-07-01",
        "price_score": "mean-path final close / next open - 1; excludes forecast dividends",
        "future_inputs": "session dates only",
        "paper_pretraining_cutoff": "2024-06 (family-level; exact checkpoint and MRVL membership unverified)",
    }
    (metrics_dir / f"{phase}_manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    print(comparison.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/kronos.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--fine-tune", type=Path, help="Phase 6 training configuration")
    args = parser.parse_args()
    training = yaml.safe_load(args.fine_tune.read_text(encoding="utf-8")) if args.fine_tune else None
    run(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.output, training)


if __name__ == "__main__":
    main()
