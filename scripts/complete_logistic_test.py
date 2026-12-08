"""Recover the recorded Phase 3 logistic fit and complete Phase 7."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml

from scripts.run_final_test import read_manifest, save_figures, test_windows, verify_hashes
from src.data.interfaces import load_ohlcv
from src.evaluation.interfaces import classification_metrics
from src.features.interfaces import prepare_splits
from src.models.baselines import LogisticDecision


def main():
    """Require a match to saved validation outputs before scoring test windows."""
    output = Path("results")
    metrics = output / "metrics"
    predictions = output / "predictions"
    phase3 = read_manifest(metrics / "phase3_manifest.yaml")
    final_path = metrics / "phase7_manifest.yaml"
    final = read_manifest(final_path)
    config = phase3["config"]
    if phase3["snapshot_sha256"] != final["snapshot_sha256"]:
        raise ValueError("Phase 3 and Phase 7 snapshots differ.")
    for key in ("data", "split", "features", "labels", "evaluation", "seed"):
        if config[key] != final["config"][key]:
            raise ValueError(f"Phase 3 and Phase 7 differ on {key}.")
    verify_hashes(phase3["snapshot_sha256"])

    name = "logistic_regression"
    original = pd.read_csv(metrics / "phase3_baselines.csv").query(
        'model == @name and setting == "within" and ticker == "MRVL"',
    ).iloc[0]
    keys = ["ticker", "decision_time", "execution_date", "label_end", "label", "excess_return"]
    original_rows = pd.read_csv(predictions / "phase3_validation.csv", parse_dates=keys[1:4])
    original_rows = original_rows.loc[original_rows.model.eq(name)].reset_index(drop=True)
    bars = load_ohlcv(config["data"])["MRVL"]
    cutoff = pd.Timestamp(config["split"]["test_start"])
    splits, scaler = prepare_splits({"MRVL": bars.loc[bars.index < cutoff]}, config)
    train_x, train = splits["train"]
    val_x, val = splits["validation"]
    pd.testing.assert_frame_equal(val[keys], original_rows[keys], check_dtype=False)

    model = LogisticDecision(float(original.selected_c), config["seed"])
    model.fit(train_x, train.label.to_numpy())
    threshold = config["evaluation"]["decision_threshold"]
    val_score = pd.Series(model.predict_scores(val_x), index=val.index)
    np.testing.assert_allclose(val_score, original_rows.hold_probability, rtol=0, atol=1e-12)
    val_action = val_score.ge(threshold).astype(int)
    np.testing.assert_array_equal(val_action, original_rows.prediction)
    validation = classification_metrics(val.label, val_score, threshold)
    validation["mean_excess_return"] = float(val.excess_return.where(val_action.eq(1), 0.0).mean())
    for field, value in validation.items():
        np.testing.assert_allclose(value, original[field], rtol=0, atol=1e-12)
    max_difference = float(np.abs(val_score - original_rows.hold_probability).max())
    print(f"Verified {len(val)} validation probabilities and all metrics; max difference {max_difference:.3g}")

    checkpoint = Path("checkpoints/phase7_logistic_regression.npz")
    np.savez(
        checkpoint, coefficients=model.model.coef_, intercept=model.model.intercept_,
        classes=model.model.classes_, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
        features=np.asarray(config["features"]["names"]), lookback_sessions=config["features"]["lookback_sessions"],
        threshold=threshold, regularization_c=float(original.selected_c), seed=config["seed"],
    )
    test_x, test = test_windows(bars, config)
    existing_path = predictions / "phase7_test_predictions.csv"
    existing = pd.read_csv(existing_path, parse_dates=keys[1:4])
    existing = existing.loc[existing.model.ne(name)]
    if len(test) != final["samples"] or existing.model.nunique() != 6:
        raise ValueError("Expected the six existing Phase 7 prediction sets.")
    for _, group in existing.groupby("model"):
        pd.testing.assert_frame_equal(group[keys].reset_index(drop=True), test[keys], check_dtype=False)

    with np.load(checkpoint, allow_pickle=False) as artifact:
        standardized = (test_x - artifact["scaler_mean"]) / artifact["scaler_scale"]
        logits = standardized.reshape(len(test), -1) @ artifact["coefficients"].T + artifact["intercept"]
        score = pd.Series(np.exp(-np.logaddexp(0, -logits[:, 0])), index=test.index)
    predicted = score.ge(threshold).astype(int)
    excess = test.excess_return.where(predicted.eq(1), 0.0)
    updated = pd.concat([existing, test.assign(
        model=name, score=score, prediction=predicted, strategy_excess_return=excess,
    )], ignore_index=True)
    updated.to_csv(existing_path, index=False)
    result_path = metrics / "phase7_test_comparison.csv"
    results = pd.read_csv(result_path)
    row = results.model.eq(name)
    values = classification_metrics(test.label, score, threshold)
    values["mean_excess_return"] = float(excess.mean())
    for field, value in {"samples": len(test), "status": "evaluated", **values}.items():
        results.loc[row, field] = value
    results.to_csv(result_path, index=False)
    validation_table = pd.read_csv(metrics / "phase6_comparison.csv").drop(columns=["setting", "ticker", "selected_c"])
    comparison = validation_table.merge(results, on="model", validate="one_to_one", suffixes=("_validation", "_test"))
    comparison.to_csv(metrics / "phase7_validation_vs_test.csv", index=False)
    save_figures(comparison, updated, output / "figures").to_csv(metrics / "phase7_confusion_matrices.csv", index=False)
    final["logistic_reconstruction"] = {
        "phase3_snapshot_sha256": phase3["snapshot_sha256"], "training_samples": len(train),
        "validation_samples": len(val), "validation_max_probability_difference": max_difference,
        "regularization_c": float(original.selected_c), "seed": config["seed"], "scikit_learn": sklearn.__version__,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    }
    final_path.write_text(yaml.safe_dump(final), encoding="utf-8")
    print(results.loc[row].to_string(index=False))


if __name__ == "__main__":
    main()
