"""Walk-forward comparison of price-model variants, using training and validation data only.

A plan file (for example configs/price_walk_forward.yaml) names a base config, the folds,
the seeds, the models and a set of variants, each a few dotted-key overrides of the base
config. An optional success_rule compares every variant with a baseline variant.
Every model of every variant is scored on the same decision dates in each fold. The test
period is cut off before any window is built.
"""

import argparse
import copy
import platform
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.run_price_models import NEURAL, build_network, training_settings
from src.data.interfaces import load_ohlcv, snapshot_paths
from src.evaluation.price import price_metrics
from src.features.interfaces import prepare_splits
from src.features.targets import PriceTarget
from src.models.price import DriftPrice, RandomWalkPrice, select_ridge


def apply_overrides(config: dict, overrides: dict) -> dict:
    """Return a copy of config with each dotted key replaced by its value."""
    result = copy.deepcopy(config)
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = result
        for key in parents:
            if key not in node:
                raise KeyError(f"Unknown config path: {dotted}")
            node = node[key]
        node[leaf] = copy.deepcopy(value)
    return result


def fold_splits(config: dict, fold_start: str, fold_end: str, inner_months: int) -> dict:
    """Return the config split for one fold; its 'validation' part is the inner period."""
    inner = (pd.Timestamp(fold_start) - pd.DateOffset(months=inner_months)).date().isoformat()
    return {**config, "split": {
        "train_start": config["split"]["train_start"], "validation_start": inner,
        "test_start": fold_start, "test_end": fold_end,
    }}


def prepare_variants(plan: dict, base: dict) -> tuple[dict, dict]:
    """Build every variant's fold windows and keep only decision dates shared by all variants."""
    prepared, provenance = {}, {}
    for name, overrides in plan["variants"].items():
        config = apply_overrides(base, overrides or {})
        cutoff = pd.Timestamp(config["split"]["test_start"])
        paths = snapshot_paths(config["data"])
        provenance[name] = {str(path): sha256(path.read_bytes()).hexdigest() for path in paths.values()}
        histories = {t: bars.loc[bars.index < cutoff] for t, bars in load_ohlcv(config["data"]).items()}
        folds = {}
        for fold, start, end in plan["folds"]:
            splits, _ = prepare_splits(histories, fold_splits(config, start, end, plan["inner_validation_months"]))
            if splits["test"][1].empty:
                raise ValueError(f"{name} has no windows in fold {fold}.")
            folds[fold] = splits
        prepared[name] = (config, folds)
    for fold, *_ in plan["folds"]:
        common = set.intersection(*(
            set(folds[fold]["test"][1].decision_time) for _, folds in prepared.values()
        ))
        for name, (_, folds) in prepared.items():
            x, rows = folds[fold]["test"]
            keep = rows.decision_time.isin(common).to_numpy()
            folds[fold]["test"] = (x[keep], rows.loc[keep].reset_index(drop=True))
            assert folds[fold]["test"][1].decision_time.is_monotonic_increasing
    return prepared, provenance


def score(rows: pd.DataFrame, predicted: np.ndarray, margin: float) -> dict:
    """Error of the predicted log price change, plus the shared price and decision metrics."""
    actual = np.log(rows.target_price / rows.decision_close).to_numpy()
    forecast = np.log(predicted / rows.decision_close.to_numpy())
    excess = np.where(predicted > rows.decision_close.to_numpy() * (1 + margin), rows.excess_return, 0.0)
    return {"log_mse": float(np.mean((forecast - actual) ** 2)),
            "worst_excess_return": float(excess.min()), **price_metrics(rows, predicted, margin)}


def run(plan: dict, output: Path) -> pd.DataFrame:
    """Train and score every model of every variant in every fold; write rows as it goes."""
    import torch
    from torch import nn

    from src.training.neural import fit_classifier

    base = yaml.safe_load(Path(plan["base_config"]).read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    prepared, provenance = prepare_variants(plan, base)
    device = torch.device(plan["device"])
    margin = base["evaluation"]["price_margin"]
    (output / "manifest.yaml").write_text(yaml.safe_dump({
        "plan": plan, "snapshot_sha256": provenance, "device": str(device),
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    }, sort_keys=False), encoding="utf-8")
    records, start = [], time.time()
    for name, (config, folds) in prepared.items():
        for fold, *_ in plan["folds"]:
            (tx, train), (ix, inner), (fx, rows) = (folds[fold][part] for part in ("train", "validation", "test"))
            target = PriceTarget().fit(train)
            ty, iy = target.transform(train), target.transform(inner)
            models = {}
            for model_name in plan["models"]:
                if model_name == "random_walk":
                    models[model_name, None] = RandomWalkPrice(target)
                elif model_name == "drift":
                    models[model_name, None] = DriftPrice()
                elif model_name == "ridge":
                    models[model_name, None] = select_ridge(tx, ty, ix, iy, config["baselines"]["ridge_alpha"])[0]
            sessions, features = tx.shape[1:]
            for model_name in (m for m in plan["models"] if m in NEURAL):
                for seed in plan["seeds"]:
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    model = build_network(model_name, sessions, features, config.get("architectures", {}))
                    _, epoch = fit_classifier(
                        model, (tx, ty), (ix, iy), training_settings(config, model_name), device, seed, nn.MSELoss(),
                    )
                    models[model_name, seed] = (model, epoch)
            for (model_name, seed), entry in models.items():
                model, epoch = entry if isinstance(entry, tuple) else (entry, None)
                predicted = target.to_price(model.predict_outputs(fx), rows.decision_close)
                records.append({
                    "variant": name, "fold": fold, "model": model_name, "seed": seed, "best_epoch": epoch,
                    "train_windows": len(train), "samples": len(rows), **score(rows, predicted, margin),
                })
            pd.DataFrame(records).to_csv(output / "folds.csv", index=False)
            print(f"{name} {fold}: {len(train)} train, {len(rows)} scored, {time.time() - start:.0f}s", flush=True)
    return pd.DataFrame(records)


def summarize(records: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average over seeds, then folds, and apply the plan's success rule, if any, against its baseline."""
    fields = ["log_mse", "price_mae", "direction_accuracy", "roc_auc", "hold_rate",
              "mean_excess_return", "worst_excess_return"]
    by_fold = records.groupby(["variant", "model", "fold"], sort=False)[fields].mean().reset_index()
    summary = by_fold.groupby(["variant", "model"], sort=False)[fields].mean().reset_index()
    rule = plan.get("success_rule")
    if rule is None:
        return summary, pd.DataFrame()
    reference = rule["baseline"]
    baseline = by_fold[by_fold.variant == reference].set_index(["model", "fold"])
    checks = []
    for (variant, model), group in by_fold[by_fold.variant != reference].groupby(["variant", "model"], sort=False):
        if model not in rule["networks"]:
            continue
        group = group.set_index("fold")
        base_rows = baseline.loc[model].loc[group.index]
        folds_better = int((group.log_mse < base_rows.log_mse).sum())
        lower_error = group.log_mse.mean() < base_rows.log_mse.mean()
        return_kept = group.mean_excess_return.mean() >= base_rows.mean_excess_return.mean()
        checks.append({
            "variant": variant, "model": model, "log_mse": group.log_mse.mean(),
            "baseline_log_mse": base_rows.log_mse.mean(), "folds_better": folds_better,
            "mean_excess_return": group.mean_excess_return.mean(),
            "baseline_mean_excess_return": base_rows.mean_excess_return.mean(),
            "passes": bool(lower_error and folds_better >= rule["min_folds_better"] and return_kept),
        })
    return summary, pd.DataFrame(checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summarize-only", action="store_true", help="Re-read folds.csv instead of training.")
    args = parser.parse_args()
    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    output = args.output or Path("results/local") / args.plan.stem
    records = pd.read_csv(output / "folds.csv") if args.summarize_only else run(plan, output)
    summary, checks = summarize(records, plan)
    summary.to_csv(output / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    if "success_rule" not in plan:
        return
    checks.to_csv(output / "rule_checks.csv", index=False)
    print(checks.round(4).to_string(index=False))
    passing = checks[checks.passes].groupby("variant").model.nunique()
    adopted = passing[passing >= plan["success_rule"]["min_networks_passing"]].index.tolist()
    if adopted:
        mean_error = checks[checks.variant.isin(adopted)].groupby("variant").log_mse.mean()
        print("Adopted:", mean_error.idxmin(), "| passing variants:", adopted)
    else:
        print(f"No variant passes for enough networks; {plan['success_rule']['baseline']} stays.")


if __name__ == "__main__":
    main()
