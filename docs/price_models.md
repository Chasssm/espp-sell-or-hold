# Price models

After the project presentation, the professor and TA asked for a richer target than a HOLD/SELL class. In this version every model predicts MRVL's **closing price 20 trading days after the decision day**, in dollars, and the HOLD/SELL decision is derived from that forecast: hold when the predicted price is above the decision day's close, sell otherwise. The realized HOLD/SELL outcome and excess return are kept only to score the decisions; no model is trained on them.

The original HOLD/SELL pipeline and its published results are unchanged. Everything below uses separate scripts and configs.

## What the models learn

| | HOLD/SELL classifiers | Price models |
|---|---|---|
| Label | 1 = HOLD, 0 = SELL | Close 20 trading days later, in dollars (`target_price`) |
| Output | HOLD probability | Predicted price |
| Loss | Binary cross-entropy | Mean squared error |
| Decision | HOLD if probability ≥ 0.5 | HOLD if predicted price > decision close |

**Training scale.** MRVL traded between about $20 and $120, and validation and test prices lie above most of the training years, so the networks do not learn dollars directly. The target is log(target price / decision close), standardized with the training windows' mean and spread. `PriceTarget.to_price` reverses both steps, so every reported prediction is a dollar price. Only training windows are used for this scaling.

**Input.** The 60-session window of the five base features plus `relative_volume` (log of the day's volume over its 20-session average). Every price model gets exactly the same input.

## Models

| Model | What it is | Settings |
|---|---|---|
| `random_walk` | Price stays at the decision close | — |
| `drift` | Training years' average 20-session move | — |
| `ridge` | Linear regression on the flattened window | Penalty chosen on validation error |
| `mlp` | Flatten → 64 → 32 → 1 | Learning rate 0.001 |
| `cnn1d` | Two 3-session convolutions (32, 64 filters) → average over time → 1 | Learning rate 0.001 |
| `lstm` | One LSTM layer of 32 units; final hidden state → 1 | Learning rate 0.0003, gradient norm clipped at 1.0 |

All networks use Adam, batch size 32, up to 50 epochs with early stopping (patience 10) on validation loss, and five seeds (42, 1, 2, 3, 4). Settings live in `configs/experiment_price.yaml`.

## Setup and data

Use the same environment as the main pipeline (see the README). The price models read the extended-history MRVL snapshot:

```
data/raw/v1_MRVL_2019-06-01_2026-12-01.csv
sha256 e2982c6740faa0b95a0dcf675993adc542ca3a210c64e3542aa4abf8cce895be
```

Snapshots are not in git. Copy this file from a teammate, then check it:

```powershell
python -m scripts.market_data --config configs/experiment_price.yaml
```

If the file is missing, this command downloads a new one, but Yahoo revises its history, so a fresh download usually has a different digest and the runs below stop with an error instead of producing different numbers. Relative volume is computed from the same file; no other download is needed.

## How to run

From the repository root (on Windows use `.\.venv\Scripts\python.exe`, on macOS or Linux `.venv/bin/python`):

| Step | Command | Time on a laptop CPU | Output |
|---|---|---|---|
| Tests | `python -m unittest discover -s tests` | seconds | Pass/fail |
| Single validation period (Jan–Aug 2025) | `python -m scripts.run_price_models` | about 30 s | `results/local/price/` |
| Walk-forward validation (7 half-year periods) | `python -m scripts.walk_forward_price --plan configs/price_walk_forward.yaml` | about 2 min | `results/local/price_walk_forward/` |

Neither run loads the test period (from September 2025): the data are cut off before any window is built. Checkpoints go to `checkpoints/price/` and, like everything under `results/local/`, stay out of git.

**Walk-forward validation** is the result to trust. Each half-year from January 2022 to August 2025 is predicted by models trained only on earlier data; the six months before it are used for early stopping and the ridge penalty, and windows whose 20-day outcome crosses a boundary are dropped. One validation period holds only about seven independent 20-day outcomes, and single-period results changed a lot in earlier experiments.

## Output files

`results/local/price/` (single validation period):

| File | Contents |
|---|---|
| `metrics/price_validation.csv` | One row per model and seed |
| `metrics/price_validation_summary.csv` | Mean and standard deviation over seeds |
| `metrics/price_losses.csv` | Training and validation loss per epoch |
| `metrics/price_manifest.yaml` | Config, snapshot digests, target scaling, versions, device, chosen ridge penalty, best epochs, checkpoint paths |
| `predictions/price_validation.csv` | Every window: decision date, close, actual and predicted price, realized outcome |

`results/local/price_walk_forward/`:

| File | Contents |
|---|---|
| `folds.csv` | One row per variant, period, model and seed |
| `summary.csv` | Averaged over seeds, then periods |
| `manifest.yaml` | Plan, snapshot digests, versions, device |

Columns:

| Column | Meaning |
|---|---|
| `log_mse` | Mean squared error of the predicted 20-day log price change (walk-forward only; lower is better) |
| `price_mae`, `price_rmse` | Average dollar error, and its root-mean-square version |
| `price_mape` | Average error as a share of the actual price |
| `direction_accuracy` | Share of windows where the predicted direction (up or down from the close) was right |
| `accuracy`, `precision`, `recall`, `f1` | The derived HOLD/SELL decisions against the realized outcome |
| `roc_auc` | Whether the predicted change ranks the real HOLD windows above the SELL windows (0.5 = chance) |
| `hold_rate` | Share of windows the model held |
| `mean_excess_return` | Average gain from following the model's decisions instead of selling at the next open |
| `worst_excess_return` | Worst single window when following the model |

## Results

Walk-forward validation, 7 periods, averaged over 5 seeds:

| Model | Error (log MSE) | Price error | Direction right | ROC-AUC | Held | Mean excess return | Worst window |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random walk | **0.0220** | **$7.21** | 53% | 0.50 | 0% | 0.00% | 0% |
| Drift (always hold) | 0.0236 | $7.59 | 47% | 0.50 | 100% | 0.73% | −23.9% |
| Ridge | 0.0258 | $8.02 | 47% | 0.59 | 83% | 0.87% | −23.0% |
| MLP | 0.0279 | $8.24 | 50% | 0.58 | 83% | 1.14% | −22.4% |
| 1D CNN | 0.0286 | $8.44 | 46% | 0.59 | 75% | 0.00% | −19.9% |
| LSTM | 0.0243 | $7.67 | 46% | 0.54 | 80% | 0.34% | −22.3% |

No model forecasts the 20-day price better than assuming it will not change. The networks rank windows better than chance (ROC-AUC 0.54–0.59), but their price level is pulled by the training years' trend: most of their error comes from 2022, after training on the 2020–21 rise. Their returns are close to always holding.

## How the settings were chosen

Every choice was tested with the walk-forward procedure against a rule fixed before the run: lower mean error over the seven periods, lower in at least 5 of 7 periods, and mean excess return not lower.

| Test | Options | Adopted |
|---|---|---|
| Input (all models) | 20- or 40-session lookback; add log VIX; add relative volume; train from 2011 | Relative volume (passed for the MLP and LSTM) |
| LSTM settings | Hidden size 16, 32, 64 × learning rate 0.001, 0.0003, with gradient clipping | 32 units, 0.0003, clipping 1.0 (error lower in 6 of 7 periods) |
| Starting forecasts from no change instead of the training average | Untuned LSTM and all networks; tuned LSTM | Not adopted: lower average error (tuned LSTM 0.0243 → 0.0229) but better only in the 4 falling periods |

Log VIX gave the best ranking (ROC-AUC 0.65–0.69) and roughly halved the worst loss, but lowered the MLP's and CNN's returns, as it did for the classifiers.

## Testing a new change

Add a variant with dotted-key overrides of `configs/experiment_price.yaml` to a copy of `configs/price_walk_forward.yaml`, together with a success rule, before running it:

```yaml
variants:
  current: {}
  shorter: {features.lookback_sessions: 20}
success_rule: {baseline: current, networks: [mlp, cnn1d, lstm], min_folds_better: 5, min_networks_passing: 2}
```

The script scores every variant on the same decision dates, writes `rule_checks.csv`, and prints which variant, if any, passes. To add a network, add it to `build_network` in `scripts/run_price_models.py` and to `price_models` in the config.

## Code

| File | Role |
|---|---|
| `src/features/labels.py` | Adds `decision_close` and `target_price` to every window |
| `src/features/targets.py` | Training scale and conversion back to dollars |
| `src/models/neural.py` | MLP, CNN and LSTM |
| `src/models/price.py` | Random walk, drift and ridge |
| `src/training/neural.py` | Training loop with a configurable loss and optional gradient clipping |
| `src/evaluation/price.py` | HOLD/SELL rule and price metrics |
| `scripts/run_price_models.py` | Single validation period |
| `scripts/walk_forward_price.py` | Walk-forward validation and success rules |
| `configs/experiment_price.yaml`, `configs/price_walk_forward.yaml` | Settings and walk-forward plan |
