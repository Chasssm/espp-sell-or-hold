"""Score frozen MRVL models once on the primary test split."""

from hashlib import sha256
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from scripts.fetch_kronos import asset_paths
from scripts.run_kronos import forecast_paths
from src.data.interfaces import load_ohlcv
from src.data.splits import split_examples
from src.evaluation.decision_rules import decide, trailing_median_models
from src.evaluation.interfaces import decision_metrics
from src.features.interfaces import build_labels
from src.features.windows import build_windows
from src.models.baselines import ConstantDecision
from src.models.kronos import predicted_excess_return
from src.models.neural import CNN1D, MLP


def read_manifest(path):
    """Read the recorded configuration for a prior phase."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def verify_hashes(files):
    """Reject any asset that differs from its recorded SHA-256."""
    for name, digest in files.items():
        if sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recorded input changed: {name}")


def test_windows(bars, config):
    """Align purged test metadata with causal feature windows and outcomes."""
    x, windows = build_windows(
        "MRVL", bars, config["features"], config["labels"]["horizon_sessions"],
    )
    outcomes = build_labels(bars, config["labels"])
    joined = windows.join(outcomes.rename(columns={"label_end": "label_end_outcome"}), on="decision_time")
    valid = joined.label.notna() & joined.label_end.eq(joined.label_end_outcome)
    _, _, test = split_examples(joined.loc[valid], config["split"])
    x = x[test.index.to_numpy()]
    rows = test.drop(columns="label_end_outcome").reset_index(drop=True)
    rows["label"] = rows.label.astype(int)
    if rows.empty or not rows.decision_time.lt(rows.execution_date).all() or not rows.execution_date.le(rows.label_end).all():
        raise ValueError("Missing or invalid test execution dates.")
    return x, rows


def score_neural(x, config, manifest, device, bars):
    """Restore saved model weights and apply each saved training scaler.

    For models that use the trailing-median rule, also score every window of the history
    (features only) so each test decision can be compared with the model's earlier scores.
    """
    scores, references, hashes = {}, {}, {}
    trailing = trailing_median_models(config["evaluation"])
    if trailing:
        ref_x, ref_rows = build_windows("MRVL", bars, config["features"], config["labels"]["horizon_sessions"])
    for name, constructor in (("mlp", MLP), ("cnn1d", CNN1D)):
        record = manifest["models"][name]
        path = Path(record["checkpoint"])
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["sessions"] != x.shape[1] or saved["features"] != config["features"]["names"]
                or saved["decision_threshold"] != config["evaluation"]["decision_threshold"]
                or saved["best_epoch"] != record["best_epoch"]):
            raise ValueError(f"Checkpoint does not match the frozen Phase 4 configuration: {name}")
        model = constructor(*x.shape[1:]) if name == "mlp" else constructor(x.shape[2])
        model.load_state_dict(saved["model_state_dict"])
        standardized = (x - saved["scaler_mean"].numpy()) / saved["scaler_scale"].numpy()
        scores[name] = model.to(device).predict_scores(standardized)
        if name in trailing:
            ref = (ref_x - saved["scaler_mean"].numpy()) / saved["scaler_scale"].numpy()
            references[name] = pd.Series(model.predict_scores(ref), index=pd.DatetimeIndex(ref_rows.decision_time))
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
    return scores, references, hashes


def score_kronos(bars, rows, config, manifest):
    """Run both pinned Kronos predictors with the frozen inference recipe."""
    settings = manifest["settings"]
    source, model_path, tokenizer_path = asset_paths(settings)
    sys.path.insert(0, str(source.resolve()))
    try:
        from model import Kronos, KronosPredictor, KronosTokenizer
    finally:
        sys.path.pop(0)
    tokenizer = KronosTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True).eval()
    model = Kronos.from_pretrained(str(model_path), local_files_only=True).eval()
    scores = {}
    for name in ("kronos_mini_zero_shot", "kronos_mini_fine_tuned"):
        if name.endswith("fine_tuned"):
            state = torch.load(manifest["training"]["checkpoint"], map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        torch.manual_seed(settings["seed"])
        predictor = KronosPredictor(
            model.eval(), tokenizer, device=manifest["device"],
            max_context=settings["max_context"], clip=settings["clip"],
        )
        forecasts = forecast_paths(
            predictor, bars, rows, config["features"]["lookback_sessions"],
            config["labels"]["horizon_sessions"], settings,
        )
        scores[name] = [predicted_excess_return(forecast) for forecast in forecasts]
    return scores


def save_figures(comparison, predictions, figures):
    """Plot validation and test metrics and confusion matrices."""
    for field, ylabel in (
        ("accuracy", "Accuracy"), ("roc_auc", "ROC-AUC"),
        ("mean_excess_return", "Mean excess return (%)"),
    ):
        values = comparison.set_index("model")[[f"{field}_validation", f"{field}_test"]]
        values.columns = ["Validation", "Test"]
        if field == "mean_excess_return":
            values *= 100
        ax = values.plot.barh(figsize=(9, 5))
        ax.set(xlabel=ylabel, ylabel="")
        ax.axvline(0, color="gray", linewidth=0.7)
        ax.figure.savefig(figures / f"phase7_{field}.png", dpi=180, bbox_inches="tight")
        plt.close(ax.figure)

    names = ("logistic_regression", "mlp", "cnn1d", "kronos_mini_zero_shot", "kronos_mini_fine_tuned")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    matrices = []
    for name, ax in zip(names, axes.flat):
        rows = predictions.loc[predictions.model.eq(name)]
        ax.set_title(name.replace("_", " "))
        if rows.empty:
            ax.text(0.5, 0.5, "Checkpoint unavailable", ha="center", va="center")
            ax.set_axis_off()
            continue
        matrix = pd.crosstab(rows.label, rows.prediction).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=len(rows))
        for actual, predicted in np.ndindex(2, 2):
            count = matrix.iloc[actual, predicted]
            ax.text(predicted, actual, str(count), ha="center", va="center")
            matrices.append({"model": name, "actual": actual, "predicted": predicted, "count": count})
        ax.set(xlabel="Predicted", ylabel="Actual")
        ax.set_xticks([0, 1], ["SELL", "HOLD"])
        ax.set_yticks([0, 1], ["SELL", "HOLD"])
    axes.flat[-1].set_axis_off()
    fig.savefig(figures / "phase7_confusion_matrices.png", dpi=180)
    plt.close(fig)
    return pd.DataFrame(matrices)


def main():
    """Evaluate and record available frozen models without fitting any estimator."""
    output = Path("results")
    metrics = output / "metrics"
    phase4 = read_manifest(metrics / "phase4_manifest.yaml")
    phase5 = read_manifest(metrics / "phase5_manifest.yaml")
    phase6 = read_manifest(metrics / "phase6_manifest.yaml")
    config = phase4["config"]
    if config["data"]["tickers"] != {"targets": ["MRVL"]}:
        raise ValueError("Expected the frozen MRVL-only configuration.")
    if any(manifest["snapshot_sha256"] != phase4["snapshot_sha256"] for manifest in (phase5, phase6)):
        raise ValueError("Phase manifests disagree on the data snapshot.")
    if phase5["settings"] != phase6["settings"] or phase5["device"] != phase6["device"]:
        raise ValueError("Phase manifests disagree on Kronos inference.")
    verify_hashes(phase4["snapshot_sha256"])
    verify_hashes(phase5["asset_sha256"])
    verify_hashes({phase6["training"]["checkpoint"]: phase6["fine_tuned_checkpoint_sha256"]})
    bars = load_ohlcv(config["data"])["MRVL"]
    x, rows = test_windows(bars, config)
    scores = {
        "immediate_sell": ConstantDecision(False).predict_scores(x),
        "buy_and_hold": ConstantDecision(True).predict_scores(x),
    }
    neural, references, checkpoint_hashes = score_neural(x, config, phase4, phase4["device"], bars)
    scores.update(neural)
    scores.update(score_kronos(bars, rows, config, phase6))

    results, predictions = [], []
    order = config["models"]["primary"]
    for name in order:
        if name not in scores:
            results.append({"model": name, "samples": 0, "status": "fitted coefficients were not saved"})
            continue
        score = pd.Series(scores[name], index=rows.index)
        actions = (score.gt(0).astype(int) if name.startswith("kronos_") else
                   decide(name, score, rows.decision_time, config["evaluation"], references.get(name)))
        excess = rows.excess_return.where(actions.eq(1), 0.0)
        results.append({"model": name, "samples": len(rows), "status": "evaluated",
                        **decision_metrics(rows.label, actions, score), "mean_excess_return": excess.mean()})
        predictions.append(rows.assign(model=name, score=score, prediction=actions, strategy_excess_return=excess))
    results = pd.DataFrame(results)
    predictions = pd.concat(predictions, ignore_index=True)
    keys = ["ticker", "decision_time", "execution_date", "label_end", "label", "excess_return"]
    for _, group in predictions.groupby("model"):
        pd.testing.assert_frame_equal(group[keys].reset_index(drop=True), rows[keys])
    validation = pd.read_csv(metrics / "phase6_comparison.csv").drop(columns=["setting", "ticker", "selected_c"])
    comparison = validation.merge(results, on="model", validate="one_to_one", suffixes=("_validation", "_test"))
    results.to_csv(metrics / "phase7_test_comparison.csv", index=False)
    comparison.to_csv(metrics / "phase7_validation_vs_test.csv", index=False)
    predictions.to_csv(output / "predictions/phase7_test_predictions.csv", index=False)
    save_figures(comparison, predictions, output / "figures").to_csv(metrics / "phase7_confusion_matrices.csv", index=False)
    summary = {
        "config": config, "samples": len(rows), "hold": int(rows.label.sum()),
        "sell": int(rows.label.eq(0).sum()),
        "first_decision": str(rows.decision_time.min().date()),
        "last_decision": str(rows.decision_time.max().date()),
        "last_label_end": str(rows.label_end.max().date()),
        "snapshot_sha256": phase4["snapshot_sha256"], "neural_checkpoint_sha256": checkpoint_hashes,
        "kronos_asset_sha256": phase5["asset_sha256"], "kronos_settings": phase6["settings"],
        "fine_tuned_checkpoint_sha256": phase6["fine_tuned_checkpoint_sha256"],
    }
    (metrics / "phase7_manifest.yaml").write_text(yaml.safe_dump(summary), encoding="utf-8")
    print({key: summary[key] for key in ("samples", "hold", "sell", "first_decision", "last_decision", "last_label_end")})
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
