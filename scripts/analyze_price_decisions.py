"""Summarize ESPP decisions from the frozen January 2020 forecast audit.

Defaults read and write the published MRVL folders; --metrics and --figures point it at another
ticker's audited run (for example the AVGO report folder written by report_price_benchmark).
"""

import argparse
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from scripts.report_price_benchmark import COLORS, NAMES, PRICE
from src.evaluation.interfaces import decision_metrics
from src.evaluation.price import price_actions

ROOT = Path("results")
METRICS = ROOT / "metrics/price_jan2020"
FIGURES = ROOT / "figures/price_jan2020"
REPORT = ROOT / "reports/price_jan2020/decision_analysis.md"
BASELINES = {"immediate_sell": "Immediate Sell", "always_hold": "Always Hold"}
DISPLAY = {**BASELINES, **NAMES}
PALETTE = {**COLORS, "immediate_sell": "#383838", "always_hold": "#AD9267"}
DECISION = ["accuracy", "precision", "recall", "f1", "roc_auc", "hold_rate",
            "mean_excess_return", "worst_window_excess_return"]
KEYS = ["ticker", "decision_time", "label_end", "execution_date", "decision_close",
        "target_price", "label", "excess_return"]


def evaluate(rows, action, rank):
    """Apply the existing finance and binary-metric semantics."""
    result = decision_metrics(rows.label, action, rank)
    returns = rows.excess_return.where(action.eq(1), 0.0)
    return {**result, "hold_rate": action.mean(), "mean_excess_return": returns.mean(),
            "worst_window_excess_return": returns.min()}


def build():
    """Verify common inputs, then aggregate saved model predictions and constant policies."""
    manifest = yaml.safe_load((METRICS / "manifest.yaml").read_text(encoding="utf-8"))
    hashes = manifest["snapshot_sha256"]["current"]
    for path, digest in hashes.items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("Pinned data digest changed.")
    config = manifest["resolved_variants"]["current"]
    plan = manifest["plan"]
    targets = config["data"]["tickers"]["targets"]
    assert set(config["data"]["tickers"]) == {"targets"} and len(targets) == 1
    assert (config["features"]["lookback_sessions"], config["labels"]["horizon_sessions"]) == (60, 20)
    assert config["evaluation"]["price_margin"] == 0
    pred = pd.read_csv(METRICS / "audited_predictions.csv", dtype={"fold": str})
    assert set(pred.variant) == {"current"} and set(pred.model) == set(NAMES)
    assert pred.price_margin.eq(0).all()
    fold_names = [str(spec[0]) for spec in plan["folds"]]
    assert set(pred.fold) == set(fold_names) and len(fold_names) == 7
    reference = pred.loc[pred.model.eq("random_walk")].reset_index(drop=True)
    rows_out = []
    coverage = []
    for fold, rows in reference.groupby("fold", sort=False):
        baseline = rows.reset_index(drop=True)
        subset = pred.loc[pred.fold.eq(fold)]
        for model, model_rows in subset.groupby("model", sort=False):
            seeds = plan["seeds"] if model in ("mlp", "cnn1d", "lstm") else (
                plan["kronos"]["inference_seeds"] if model.startswith("kronos_") else [-1])
            assert set(model_rows.seed) == set(seeds)
            for seed, forecast in model_rows.groupby("seed"):
                forecast = forecast.reset_index(drop=True)
                pd.testing.assert_frame_equal(forecast[KEYS], baseline[KEYS])
                rank = np.log(forecast.predicted_price / forecast.decision_close)
                action = price_actions(forecast.predicted_price.to_numpy(), forecast.decision_close, 0)
                rows_out.append(dict(fold=fold, model=model, seed=seed, **evaluate(forecast, action, rank)))
        for model, value in (("immediate_sell", 0), ("always_hold", 1)):
            action = pd.Series(value, index=baseline.index)
            # Tied ranking scores give AUC 0.5 when both realized classes are present.
            rows_out.append(dict(fold=fold, model=model, seed=-1, **evaluate(baseline, action, action)))
        directional = baseline.target_price.gt(baseline.decision_close)
        coverage.append(dict(fold=fold, windows=len(baseline),
                             direction_label_disagreements=int(directional.ne(baseline.label).sum())))
    by_seed = pd.DataFrame(rows_out)
    by_fold = by_seed.groupby(["fold", "model"], sort=False)[DECISION].mean()
    aggregate = by_fold.groupby("model")[DECISION].mean().reindex(DISPLAY)
    aggregate["minimum_window_across_seeds_and_folds"] = by_seed.groupby("model").worst_window_excess_return.min()
    post_names = reference.loc[reference.pretraining_period.eq("post_reported_cutoff"), "fold"].unique()
    post = by_fold.loc[post_names].groupby("model")[DECISION].mean().reindex(DISPLAY)

    returns = by_fold.mean_excess_return.unstack("model")
    wins = pd.DataFrame({
        "beat_immediate_sell": returns.gt(returns.immediate_sell + 1e-12, axis=0).sum(),
        "beat_always_hold": returns.gt(returns.always_hold + 1e-12, axis=0).sum(),
        "beat_both": returns.gt(returns[["immediate_sell", "always_hold"]].max(axis=1) + 1e-12, axis=0).sum(),
    }).reindex(DISPLAY)
    price = pd.read_csv(METRICS / "table_a_forecast_aggregate.csv").set_index("model")
    joint = price[[f"{key}_mean" for key in PRICE]].rename(columns=lambda key: key.removesuffix("_mean")).join(
        aggregate[["accuracy", "roc_auc", "mean_excess_return", "worst_window_excess_return"]],
        how="outer",
    ).reindex(DISPLAY)
    # The historical classifiers were trained on MRVL only, so other tickers skip this match.
    if targets != ["MRVL"]:
        matched = []
    else:
        matched = _match_historical(reference)
    pd.DataFrame(coverage).to_csv(METRICS / "decision_execution_gap.csv", index=False)
    for name, frame in (
        ("decision_per_seed", by_seed.set_index(["fold", "model", "seed"])),
        ("decision_per_fold", by_fold), ("decision_aggregate", aggregate), ("decision_post_cutoff", post),
        ("decision_fold_wins", wins), ("decision_joint", joint),
    ):
        frame.to_csv(METRICS / f"{name}.csv")
    return aggregate, by_fold, post, wins, joint, pd.DataFrame(coverage), len(matched)


def _match_historical(reference):
    """Check that the MRVL classifier validation outcomes match the price run's outcomes."""
    historical = pd.read_csv(ROOT / "predictions/phase4_validation.csv")
    old = historical.loc[historical.model.eq("mlp"), ["ticker", "decision_time", "label_end", "label",
                                                     "execution_date", "excess_return"]]
    matched = old.merge(reference, on=["ticker", "decision_time", "label_end"], suffixes=("_old", "_price"),
                        validate="one_to_one")
    assert matched.label_old.eq(matched.label_price).all()
    assert matched.execution_date_old.eq(matched.execution_date_price).all()
    np.testing.assert_allclose(matched.excess_return_old, matched.excess_return_price, atol=1e-12)
    return matched


def plot(aggregate, by_fold, joint):
    """Save report and presentation versions of the decision figures."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"decision_{name}.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    for field, label, scale in (
        ("accuracy", "SELL/HOLD accuracy (%)", 100), ("roc_auc", "ROC-AUC", 1),
        ("mean_excess_return", "Mean excess return (%)", 100),
        ("worst_window_excess_return", "Mean fold worst-window return (%)", 100),
    ):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.barh(list(DISPLAY.values()), aggregate[field] * scale, color=[PALETTE[m] for m in DISPLAY])
        ax.invert_yaxis()
        ax.axvline(0, color="#333333", linewidth=0.7)
        ax.set(xlabel=label)
        save(fig, field)

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for model, name in DISPLAY.items():
        values = by_fold.xs(model, level="model").mean_excess_return * 100
        ax.plot(values.index, values, marker="o", color=PALETTE[model], label=name)
    ax.set(xlabel="Development fold", ylabel="Mean excess return (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "financial_by_fold")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for model, row in joint.dropna(subset="price_mae").iterrows():
        ax.scatter(row.price_mae, row.mean_excess_return * 100, color=PALETTE[model], label=DISPLAY[model], s=48)
    ax.set(xlabel="Terminal-close MAE (USD)", ylabel="Mean excess return (%)")
    ax.axhline(0, color="#333333", linewidth=0.7)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "mae_vs_excess_return")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, field, label, scale in zip(axes, ["accuracy", "roc_auc", "mean_excess_return"],
                                       ["Accuracy (%)", "ROC-AUC", "Mean excess return (%)"], [100, 1, 100]):
        for model in ("kronos_mini_zero_shot", "kronos_mini_fine_tuned"):
            values = by_fold.xs(model, level="model")[field]
            ax.plot(values.index, values * scale, color=PALETTE[model], label=DISPLAY[model], marker="o")
        ax.set(ylabel=label)
        ax.tick_params(axis="x", rotation=40)
    axes[0].legend(fontsize=8)
    save(fig, "kronos_by_fold")


def main():
    global METRICS, FIGURES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=METRICS, help="Folder with manifest.yaml and audited tables.")
    parser.add_argument("--figures", type=Path, default=FIGURES, help="Folder for the decision figures.")
    args = parser.parse_args()
    METRICS, FIGURES = args.metrics, args.figures
    FIGURES.mkdir(parents=True, exist_ok=True)
    aggregate, folds, post, wins, joint, gap, matched = build()
    plot(aggregate, folds, joint)
    print(joint.round(5).to_string())
    print(aggregate.round(5).to_string())
    print(wins.to_string())
    print(post.round(5).to_string())
    print(gap.to_string(index=False))
    print("Matched historical validation outcomes:", matched)
    print("Descriptive Spearman MAE versus excess return:", spearmanr(
        joint.dropna(subset="price_mae").price_mae, joint.dropna(subset="price_mae").mean_excess_return,
    ).statistic)


if __name__ == "__main__":
    main()
