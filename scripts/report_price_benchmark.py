"""Audit and render a completed eight-model walk-forward run (MRVL, or the one ticker in its manifest)."""

import argparse
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import yaml

from scripts.walk_forward_price import prepare_variants, score


NAMES = {
    "random_walk": "Random Walk", "drift": "Drift", "ridge": "Ridge",
    "mlp": "MLP", "cnn1d": "1D CNN", "lstm": "LSTM",
    "kronos_mini_zero_shot": "Kronos Zero-shot",
    "kronos_mini_fine_tuned": "Kronos Fine-tuned",
}
COLORS = dict(zip(NAMES, ("#526170", "#8A673C", "#8176A8", "#287D8E",
                          "#3866A3", "#28734E", "#D47435", "#BE496B"), strict=True))
PRICE = ["price_mae", "price_rmse", "price_mape", "log_mse", "direction_accuracy"]
DECISION = ["roc_auc", "accuracy", "hold_rate", "mean_excess_return", "worst_excess_return"]
IDS = ["ticker", "decision_time", "label_end", "decision_close", "target_price"]
KEY = ["variant", "fold", "model", "seed"]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def audit(output):
    """Rebuild bounded outcomes and verify every saved combination and metric."""
    manifest = yaml.safe_load((output / "manifest.yaml").read_text(encoding="utf-8"))
    plan = manifest["plan"]
    base = yaml.safe_load(Path(plan["base_config"]).read_text(encoding="utf-8"))
    prepared, snapshot, _ = prepare_variants(plan, base)
    if snapshot != manifest["snapshot_sha256"]:
        raise ValueError("Snapshot provenance changed.")
    for name, expected in manifest["kronos"]["asset_sha256"].items():
        if digest(name) != expected:
            raise ValueError(f"Kronos source or initial checkpoint changed: {name}")
    metrics = pd.read_csv(output / "folds.csv", dtype={"fold": str})
    pred = pd.read_csv(output / "predictions.csv", dtype={"fold": str},
                       parse_dates=["decision_time", "label_end"])
    if (pred.duplicated(KEY + ["ticker", "decision_time", "label_end"]).any()
            or pred[IDS + ["predicted_price"]].isna().any().any()
            or not np.isfinite(pred[["decision_close", "target_price", "predicted_price"]]).all().all()
            or not pred.predicted_price.gt(0).all()):
        raise ValueError("Missing, duplicate, or invalid forecasts.")
    expected_keys = set()
    within, audited = [], []
    metrics = metrics.assign(seed=metrics.seed.fillna(-1)).set_index(KEY, verify_integrity=True)
    pred["seed"] = pred.seed.fillna(-1)
    groups = dict(iter(pred.groupby(KEY, sort=False)))
    for variant, (config, folds) in prepared.items():
        margin = config["evaluation"]["price_margin"]
        for fold_id, start, end in plan["folds"]:
            fold = str(fold_id)
            splits = folds[fold_id]
            train, inner, outer = (splits[part][1] for part in ("train", "validation", "test"))
            inner_start = pd.Timestamp(start) - pd.DateOffset(months=plan["inner_validation_months"])
            assert train.label_end.max() < inner_start <= inner.decision_time.min()
            assert inner.label_end.max() < pd.Timestamp(start) <= outer.decision_time.min()
            assert outer.label_end.max() < pd.Timestamp(end) <= pd.Timestamp(base["split"]["test_start"])
            within.append(dict(fold=fold, train=len(train), inner=len(inner), evaluation=len(outer)))
            for model in plan["models"]:
                seeds = ([-1] if model in ("random_walk", "drift", "ridge") else
                         plan["kronos"]["inference_seeds"] if model.startswith("kronos_") else plan["seeds"])
                for index, seed in enumerate(seeds):
                    key = (variant, fold, model, seed)
                    expected_keys.add(key)
                    group = groups[key].reset_index(drop=True)
                    pd.testing.assert_frame_equal(group[IDS], outer[IDS], check_dtype=False,
                                                  rtol=0, atol=1e-10)
                    audited.append(group.assign(
                        execution_date=outer.execution_date.to_numpy(),
                        label=outer.label.to_numpy(),
                        excess_return=outer.excess_return.to_numpy(),
                        price_margin=margin,
                    ))
                    record = metrics.loc[key]
                    assert record.samples == len(outer)
                    for field, value in score(outer, group.predicted_price.to_numpy(), margin).items():
                        if value is None:
                            assert pd.isna(record[field])
                        else:
                            np.testing.assert_allclose(record[field], value, rtol=0, atol=1e-10,
                                                       err_msg=f"{key} {field}")
                    if model == "kronos_mini_fine_tuned":
                        assert record.training_seed == plan["kronos"]["training_seeds"][index]
                        assert record.train_windows == len(train) and record.inner_windows == len(inner)
                        checkpoint = Path(record.checkpoint)
                        assert digest(checkpoint) == record.checkpoint_sha256
                        losses = pd.read_csv(checkpoint.with_name("losses.csv"))
                        assert losses.loc[losses.validation_loss.idxmin(), "epoch"] == record.best_epoch
                        np.testing.assert_allclose(losses.validation_loss.min(), record.best_validation_loss)
    assert set(metrics.index) == expected_keys
    assert set(pred[KEY].itertuples(index=False, name=None)) == expected_keys
    tuned = metrics.reset_index().query('model == "kronos_mini_fine_tuned"')
    assert tuned.checkpoint.is_unique
    pd.DataFrame(within).to_csv(output / "fold_coverage.csv", index=False)
    return metrics.reset_index(), pd.concat(audited, ignore_index=True), manifest


def tables(metrics, destination):
    """Aggregate across seeds within each fold, then weight folds equally."""
    fields = PRICE + DECISION
    fold = metrics.groupby(["fold", "model"], sort=False)[fields].mean()
    seed_sd = metrics.groupby(["fold", "model"], sort=False)[fields].std()
    aggregate = fold.groupby("model").agg(["mean", "std"]).reindex(NAMES)
    aggregate.columns = [f"{metric}_{'mean' if stat == 'mean' else 'fold_sd'}"
                         for metric, stat in aggregate.columns]
    for field in PRICE:
        aggregate[f"{field}_mean_within_fold_seed_sd"] = seed_sd[field].groupby("model").mean()
    aggregate[[column for column in aggregate if any(column.startswith(f"{field}_") for field in PRICE)]].to_csv(
        destination / "table_a_forecast_aggregate.csv")
    fold[["price_mae", "price_rmse", "log_mse"]].to_csv(destination / "table_b_forecast_by_fold.csv")
    zero = fold.xs("kronos_mini_zero_shot", level="model")
    fine = fold.xs("kronos_mini_fine_tuned", level="model")
    kronos = pd.DataFrame(index=zero.index)
    for field in ["price_mae", "price_rmse", "log_mse", "direction_accuracy"]:
        kronos[f"{field}_zero_shot"] = zero[field]
        kronos[f"{field}_fine_tuned"] = fine[field]
        kronos[f"{field}_delta"] = fine[field] - zero[field]
    kronos["price_mae_percent_change"] = 100 * kronos.price_mae_delta / kronos.price_mae_zero_shot
    timing = metrics.groupby(["fold", "model"])[["training_seconds", "inference_seconds"]].mean()
    kronos["fine_tuned_training_mean_seconds"] = timing.xs("kronos_mini_fine_tuned", level="model").training_seconds
    for model, suffix in [("kronos_mini_zero_shot", "zero_shot"), ("kronos_mini_fine_tuned", "fine_tuned")]:
        kronos[f"{suffix}_inference_mean_seconds"] = timing.xs(model, level="model").inference_seconds
    kronos.to_csv(destination / "table_c_kronos_by_fold.csv")
    wins = {field: int((kronos[f"{field}_delta"] < 0).sum()) for field in PRICE[:2] + ["log_mse"]}
    wins["direction_accuracy"] = int((kronos.direction_accuracy_delta > 0).sum())
    pd.Series(wins, name="folds_improved").to_csv(destination / "table_c_kronos_improvements.csv")
    post = metrics.loc[metrics.pretraining_period.eq("post_reported_cutoff")]
    post = post.groupby(["fold", "model"])[PRICE].mean().groupby("model").mean().reindex(NAMES)
    post.to_csv(destination / "table_d_post_reported_cutoff.csv")
    secondary = fold.groupby("model")[DECISION].mean().reindex(NAMES)
    secondary["minimum_window_across_folds_and_seeds"] = metrics.groupby("model").worst_excess_return.min()
    secondary.to_csv(destination / "table_e_decisions.csv")
    seed_sd.to_csv(destination / "within_fold_seed_sd.csv")
    return fold, aggregate, kronos, post, secondary


def figures(fold, aggregate, kronos, pred, metrics, destination):
    """Generate both print and slide versions with fixed model colors."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "pdf.fonttype": 42})

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(destination / f"{name}.{ext}", dpi=240, bbox_inches="tight")
        plt.close(fig)

    for field, label in [("price_mae", "MAE (USD)"), ("price_rmse", "RMSE (USD)"),
                         ("log_mse", "Log-ratio MSE")]:
        fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
        ax.barh(list(NAMES.values()), aggregate[f"{field}_mean"],
                xerr=aggregate[f"{field}_fold_sd"], color=list(COLORS.values()), capsize=3)
        ax.invert_yaxis()
        ax.set(xlabel=f"{label}, equal-fold mean ± fold SD")
        save(fig, f"aggregate_{field}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for ax, field, label in zip(axes, ["price_mae", "price_rmse", "log_mse"],
                                ["MAE (USD)", "RMSE (USD)", "Log-ratio MSE"], strict=True):
        for model, name in NAMES.items():
            series = fold.xs(model, level="model")[field]
            ax.plot(series.index, series, "o-", color=COLORS[model], label=name, markersize=4)
        ax.set(ylabel=label)
        ax.tick_params(axis="x", rotation=45)
    axes[-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "per_fold_forecast_errors")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, field, label in zip(axes.flat, ["price_mae", "price_rmse", "log_mse", "direction_accuracy"],
                               ["MAE (USD)", "RMSE (USD)", "Log-ratio MSE", "Directional accuracy"], strict=True):
        for suffix in ("zero_shot", "fine_tuned"):
            model = f"kronos_mini_{suffix}"
            ax.plot(kronos.index, kronos[f"{field}_{suffix}"], "o-", color=COLORS[model], label=NAMES[model])
        ax.set(ylabel=label)
        ax.tick_params(axis="x", rotation=25)
    axes[0, 0].legend()
    save(fig, "kronos_zero_shot_vs_fine_tuned")

    final = pred.loc[pred.fold.eq("2025")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (model, name) in zip(axes.flat, NAMES.items(), strict=True):
        values = final.loc[final.model.eq(model)].groupby("label_end")[["target_price", "predicted_price"]].mean()
        ax.plot(values.index, values.target_price, color="#262626", label="Actual")
        ax.plot(values.index, values.predicted_price, color=COLORS[model], label="Forecast")
        ax.set_title(name)
        ax.tick_params(axis="x", rotation=35)
    axes[0, 0].legend()
    fig.supxlabel("Target date, January–August 2025 fold")
    fig.supylabel("20-session terminal close (USD)")
    save(fig, "terminal_close_2025")

    errors = (pred.assign(error=pred.predicted_price - pred.target_price)
              .groupby(["model", "fold", "label_end"]).error.mean())
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    box = ax.boxplot([errors.xs(model, level="model").to_numpy() for model in NAMES],
                    orientation="horizontal", tick_labels=list(NAMES.values()), patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], COLORS.values(), strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set(xlabel="Forecast minus actual close (USD), seed mean per window")
    ax.invert_yaxis()
    save(fig, "forecast_error_distribution")

    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    seeded = metrics.loc[metrics.seed.ne(-1)]
    for index, (model, name) in enumerate((pair for pair in NAMES.items() if pair[0] in set(seeded.model))):
        values = seeded.loc[seeded.model.eq(model)].groupby("seed").price_mae.mean()
        ax.scatter(values, np.full(len(values), index), label=name, color=COLORS[model], alpha=0.85)
    ax.set_yticks(range(len(seeded.model.unique())), labels=[NAMES[m] for m in NAMES if m in set(seeded.model)])
    ax.set(xlabel="Equal-fold MAE (USD); each point is one seed or seed pair")
    ax.invert_yaxis()
    save(fig, "forecast_seed_variability")


def write_report(destination, fold, aggregate, kronos, post, secondary, pred, metrics, manifest):
    """Write an evidence-linked summary from the audited tables."""
    def winner(series):
        return NAMES[series.idxmin()]

    def named_order(series):
        return ", ".join(NAMES[name] for name in series.sort_values().index)

    mae = fold.price_mae.unstack("model")
    random_walk = mae.random_walk
    winners = mae.idxmin(axis=1).map(NAMES)
    wins = (mae.lt(random_walk, axis=0)).sum().drop("random_walk")
    regime = pred.loc[pred.model.eq("random_walk")].groupby("fold").apply(
        lambda rows: np.log(rows.target_price / rows.decision_close).mean(), include_groups=False)
    regimes = pd.DataFrame({
        "mean_realized_log_change": regime, "mae_winner": winners,
        "lstm_minus_mlp_mae": mae.lstm - mae.mlp,
        "lstm_minus_cnn_mae": mae.lstm - mae.cnn1d,
    })
    regimes.to_csv(destination / "regime_diagnostics.csv")
    seeds = aggregate["price_mae_mean_within_fold_seed_sd"].dropna()
    best_non_kronos = aggregate.loc[[m for m in NAMES if not m.startswith("kronos_")], "price_mae_mean"].idxmin()
    snapshot_hash = next(iter(manifest["snapshot_sha256"]["current"].values()))
    ticker = manifest["resolved_variants"]["current"]["data"]["tickers"]["targets"][0]
    training = metrics.training_seconds.sum()
    inference = metrics.inference_seconds.sum()
    lines = [
        f"# {ticker} terminal-close walk-forward benchmark",
        "",
        "## Dataset and methodology",
        "",
        f"The benchmark used the local January 2020 {ticker} snapshot with SHA-256 `{snapshot_hash}`. "
        "The snapshot contains 1,737 daily bars from January 2, 2020 through November 30, 2026. "
        "Model preparation used bars before September 1, 2025 only. The exact snapshot was verified before processing.",
        "",
        "Every forecast targets the close 20 sessions ahead using a 60-session historical window. "
        "Local regressors use six features and training-only scaling of features and log-ratio targets. "
        "Kronos consumes raw OHLCV and known future session timestamps, then returns the terminal close of the mean of five sampled paths. "
        "Each fine-tune starts from the same pretrained predictor with a frozen tokenizer. "
        "Each fold uses an earlier six-month inner validation period for checkpoint selection and purges boundary-crossing outcomes.",
        "",
        f"The audit verified {metrics.fold.nunique()} folds, {len(metrics)} model–fold–seed records, "
        f"{len(pred):,} predictions, and {int(metrics.checkpoint.notna().sum())} fine-tuned checkpoints. "
        "Prediction keys and realized terminal closes matched within each fold, and all stored metrics were recomputed.",
        "",
        "## Tables and figures",
        "",
        "- [Table A: aggregate forecasts](table_a_forecast_aggregate.csv)",
        "- [Table B: per-fold forecast errors](table_b_forecast_by_fold.csv)",
        "- [Table C: Kronos deltas and runtime](table_c_kronos_by_fold.csv) and [counts of improved folds](table_c_kronos_improvements.csv)",
        "- [Table D: folds after the reported pretraining cutoff](table_d_post_reported_cutoff.csv)",
        "- [Table E: secondary decisions](table_e_decisions.csv)",
        "- [Audited predictions with realized outcomes](audited_predictions.csv)",
        "- [Seed SD within each fold](within_fold_seed_sd.csv) and [descriptive regime diagnostics](regime_diagnostics.csv)",
        "",
        "Tables first average seeds within each model and fold, then weight folds equally. "
        "Fold SD is the sample standard deviation of the fold means. Seed SD is the mean of the sample standard deviations within folds, "
        "with blanks for deterministic baselines. Fold-level RMSE is averaged across folds and differs from a single pooled RMSE. "
        "MAPE, directional accuracy, hold rate, and return columns are fractions. Table C uses fine-tuned minus zero-shot deltas. "
        "Table E shows both mean fold worst-window return and the minimum across all folds and seeds.",
        "",
        "| Model | MAE (USD) | RMSE (USD) | MAPE | Log-ratio MSE | Directional accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, row in aggregate.iterrows():
        lines.append(f"| {NAMES[model]} | {row.price_mae_mean:.3f} | {row.price_rmse_mean:.3f} | "
                     f"{row.price_mape_mean:.2%} | {row.log_mse_mean:.5f} | {row.direction_accuracy_mean:.2%} |")
    lines += ["", "Each figure is available as a PNG and PDF.", ""]
    for name, title in [
        ("aggregate_price_mae", "Aggregate MAE"), ("aggregate_price_rmse", "Aggregate RMSE"),
        ("aggregate_log_mse", "Aggregate log-ratio MSE"), ("per_fold_forecast_errors", "Per-fold error"),
        ("kronos_zero_shot_vs_fine_tuned", "Kronos comparison"), ("terminal_close_2025", "2025 terminal closes"),
        ("forecast_error_distribution", "Forecast error distributions"), ("forecast_seed_variability", "Seed variability"),
    ]:
        lines.append(f"- {title} [PNG]({name}.png) · [PDF]({name}.pdf)")
    lines += [
        "",
        "## Findings",
        "",
        f"- **Kronos versus local models.** The best local MAE is {aggregate.loc[best_non_kronos, 'price_mae_mean']:.3f} USD "
        f"({NAMES[best_non_kronos]}). Kronos zero-shot and fine-tuned MAEs are "
        f"{aggregate.loc['kronos_mini_zero_shot', 'price_mae_mean']:.3f} and "
        f"{aggregate.loc['kronos_mini_fine_tuned', 'price_mae_mean']:.3f} USD. Table A gives the other error measures.",
        f"- **Fine-tuning.** Lower MAE in {int(kronos.price_mae_delta.lt(0).sum())}/7 folds, "
        f"lower RMSE in {int(kronos.price_rmse_delta.lt(0).sum())}/7, "
        f"lower log-ratio MSE in {int(kronos.log_mse_delta.lt(0).sum())}/7, "
        f"and higher directional accuracy in {int(kronos.direction_accuracy_delta.gt(0).sum())}/7. "
        "The per-fold signs and magnitudes are in Table C.",
        f"- **LSTM and market conditions.** LSTM beat MLP on MAE in {int(mae.lstm.lt(mae.mlp).sum())}/7 folds "
        f"and CNN in {int(mae.lstm.lt(mae.cnn1d).sum())}/7. "
        f"Among folds with a positive average realized 20-session log change, the corresponding counts are "
        f"{int(regimes.loc[regime.gt(0), 'lstm_minus_mlp_mae'].lt(0).sum())} and "
        f"{int(regimes.loc[regime.gt(0), 'lstm_minus_cnn_mae'].lt(0).sum())} of {int(regime.gt(0).sum())}. "
        f"Among negative-change folds they are "
        f"{int(regimes.loc[regime.lt(0), 'lstm_minus_mlp_mae'].lt(0).sum())} and "
        f"{int(regimes.loc[regime.lt(0), 'lstm_minus_cnn_mae'].lt(0).sum())} of {int(regime.lt(0).sum())}. "
        "These are descriptive fold groupings.",
        f"- **Random Walk.** The most frequent challenger beat it on MAE in {int(wins.max())}/7 folds "
        f"({', '.join(NAMES[m] for m in wins.index[wins.eq(wins.max())])}). "
        f"The aggregate MAE leader was {winner(aggregate.price_mae_mean)}.",
        f"- **Metric sensitivity.** Dollar MAE ranking: {named_order(aggregate.price_mae_mean)}. "
        f"Log-ratio MSE ranking: {named_order(aggregate.log_mse_mean)}. "
        "The measures weight price levels and large misses differently.",
        f"- **After the reported cutoff.** The two eligible folds are 2024H2 and January–August 2025. "
        f"The MAE leader was {winner(post.price_mae)} and the log-ratio MSE leader was {winner(post.log_mse)}. "
        f"This is a sensitivity comparison, since exact checkpoint and tokenizer cutoffs and {ticker} membership are unverified.",
        f"- **Seed sensitivity.** Across stochastic models, mean within-fold MAE SD ranged from "
        f"{seeds.min():.3f} USD ({NAMES[seeds.idxmin()]}) to {seeds.max():.3f} USD ({NAMES[seeds.idxmax()]}). "
        "Kronos fine-tuned variability reflects paired training and inference seeds.",
        "",
        "## Computational cost",
        "",
        f"The 35 Kronos fine-tunes recorded {training:.1f} seconds in total. "
        f"The 70 Kronos inference passes recorded {inference:.1f} seconds. "
        f"Captured device settings were {manifest['device']} for local networks and "
        f"{manifest['plan']['kronos']['device']} for Kronos. These timings exclude local model fits, "
        "initialization outside the timed regions, and output and reporting overhead.",
        "",
        "## Interpretation and limitations",
        "",
        "Performance changes across folds are consistent with non-stationary market conditions. "
        "The sample is too small to isolate regime effects, and the training sets differ across folds. "
        "Limited stock-specific training data, the difference between a native token loss and terminal dollar error, "
        "and error accumulation in 20 autoregressive steps are plausible explanations for Kronos results. "
        "The benchmark does not isolate those effects from the differences between direct forecasts and multi-step forecasts.",
        "",
        "Twenty-session windows overlap. Repeated seeds reuse the same realized market paths. "
        "The reported variability is descriptive and supplies neither independent observations nor significance tests. "
        "Several local choices were made on development folds. The primary test dates were excluded from model preparation. "
        "The full-fold Kronos result is retrospective because five folds may overlap the paper’s reported pretraining period, "
        "and public model release also follows part of the post-cutoff period.",
        "",
        "For cross-industry evaluation, predefine tickers and splits, pin each vendor snapshot, preserve a Random Walk benchmark, "
        "and report per-stock scores with an equal-stock average. A held-out-stock design can keep target securities out of "
        "fitting and selection. Time-blocked comparisons would better reflect the dependence induced by overlapping targets.",
        "",
        "The decision rule and realized economic outcome use different comparison prices. The forecast rule uses the known "
        "decision close. The realized outcome uses next-open sale and dividends. Decision returns are secondary hypothetical "
        "lot outcomes under the existing cost and tax assumptions.",
        "",
        "Pretraining evidence: [Kronos paper](https://arxiv.org/html/2508.02739v1) and "
        "[Kronos-mini public checkpoint history](https://huggingface.co/NeoQuasar/Kronos-mini/commits/main).",
    ]
    (destination / "experimental_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metrics, pred, manifest = audit(args.output)
    destination = args.output / "report"
    destination.mkdir(exist_ok=True)
    pred.to_csv(destination / "audited_predictions.csv", index=False)
    fold, aggregate, kronos, post, secondary = tables(metrics, destination)
    figures(fold, aggregate, kronos, pred, metrics, destination)
    pd.Series({
        "validation_status": "passed",
        "folds": metrics.fold.nunique(),
        "model_fold_seed_combinations": len(metrics),
        "prediction_rows": len(pred),
        "fine_tuned_checkpoints_verified": metrics.checkpoint.notna().sum(),
        "kronos_training_seconds_sum": metrics.training_seconds.sum(),
        "kronos_inference_seconds_sum": metrics.inference_seconds.sum(),
    }, name="value").to_csv(destination / "audit_summary.csv")
    write_report(destination, fold, aggregate, kronos, post, secondary, pred, metrics, manifest)
    print((destination / "audit_summary.csv").read_text())


if __name__ == "__main__":
    main()
