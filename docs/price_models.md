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

**Input.** The 60-session window of the five base features plus `relative_volume` (log of the day's volume over its 20-session average). Every local price model gets the same feature input.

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


## Kronos-mini in the terminal-price benchmark

The unified plan extends the seven existing MRVL development folds with zero-shot and predictor-only fine-tuned Kronos-mini. Every model uses the same eligible decision and outcome dates and is scored on the dollar close 20 sessions ahead. Local models use the engineered 60-session feature windows. Kronos uses 60 historical OHLCV bars and future session timestamps through its pretrained interface.

The pinned upstream predictor decodes five paths, averages across the path axis at each step, then reverses its historical-window normalization. The adapter reads the 20th close from that mean path. The secondary decision holds only when this forecast exceeds the observed decision close. MAE, RMSE, MAPE, log-return MSE, directional accuracy, ROC-AUC, decision accuracy, hold rate, mean excess return, and worst-window return use the common scorer.

Zero-shot leaves weights frozen. Fine-tuning reloads the original predictor for each fold and seed, freezes the tokenizer, and uses its native shifted dual-token loss on the 20-session suffix. Prefix-only normalization keeps target values out of the normalization statistics. Earlier observations can warm up the prefix. Training targets end before inner validation, and inner targets end before the outer scoring period. The plan uses the existing AdamW settings and pairs five configurable training seeds with five separately recorded inference seeds. Local model settings are inherited from the existing price plan.

The [Kronos paper](https://arxiv.org/html/2508.02739v1) reports family-level training data through June 2024, including NASDAQ data. Model- and tokenizer-specific cutoffs and MRVL membership are unverified. The full summary is retrospective and includes potentially overlapping periods. The separate post-reported-cutoff summary begins with 2024H2, which does not establish checkpoint-specific independence or historical deployability. The [mini weight history](https://huggingface.co/NeoQuasar/Kronos-mini/commits/main) shows public weights from July 2025. Earlier folds remain retrospective even in the post-cutoff subset.

From the repository root, first place the exact hashed MRVL snapshot listed above into the local cache. Install the pinned inference dependencies and fetch the recorded Kronos assets if needed. The benchmark fails on a missing or mismatched snapshot. Its run command does not download market data.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-kronos.txt
.\.venv\Scripts\python.exe -m scripts.fetch_kronos
.\.venv\Scripts\python.exe -m scripts.walk_forward_price --plan configs/price_walk_forward_kronos.yaml --models kronos_mini_zero_shot --output results/local/price_kronos_zero
.\.venv\Scripts\python.exe -m scripts.walk_forward_price --plan configs/price_walk_forward_kronos.yaml --models kronos_mini_fine_tuned --output results/local/price_kronos_fine
.\.venv\Scripts\python.exe -m scripts.walk_forward_price --plan configs/price_walk_forward_kronos.yaml
```

The last command runs the unified comparison. Outputs include `predictions.csv`, `folds.csv`, `summary.csv`, `summary_post_reported_cutoff.csv`, and `manifest.yaml`. Per-fold fine-tuned weights and epoch histories are under the run's `checkpoints/` directory. The full default plan fits 35 Kronos predictors, runs 70 Kronos inference passes over fold windows, and fits 105 local neural models. Time one fold and seed on the intended GPU before allocating time for the full run.

## January 2020 eight-model results

This separate run used the pinned January 2020 MRVL snapshot, seven walk-forward development folds, and five seeds for stochastic models. The June 2019 six-model experiment and the original binary classification test remain separate comparisons. These development folds do not provide an independent final-test estimate.

| Model | MAE (USD) | RMSE (USD) | MAPE | Log-ratio MSE | Direction accuracy | Decision ROC-AUC | Decision accuracy | Held | Mean excess return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Walk | 7.21 | 9.15 | 11.55% | 0.0220 | 53.2% | 0.500 | 52.6% | 0.0% | +0.00% |
| Drift | 7.71 | 9.71 | 12.62% | 0.0242 | 46.8% | 0.500 | 47.4% | 100.0% | +0.73% |
| Ridge | 8.08 | 10.07 | 13.39% | 0.0258 | 50.1% | 0.563 | 50.1% | 81.4% | +1.50% |
| MLP | 8.13 | 10.07 | 13.50% | 0.0262 | 49.7% | 0.578 | 49.1% | 80.8% | +1.36% |
| 1D CNN | 9.59 | 11.62 | 15.76% | 0.0336 | 39.2% | 0.561 | 38.7% | 71.9% | -0.08% |
| LSTM | 8.05 | 9.92 | 13.16% | 0.0251 | 44.5% | 0.544 | 44.1% | 80.6% | +0.53% |
| Kronos-mini zero-shot | 7.74 | 9.89 | 12.09% | 0.0255 | 57.1% | 0.666 | 56.4% | 47.3% | +0.93% |
| Kronos-mini fine-tuned | 8.41 | 10.50 | 13.32% | 0.0279 | 54.7% | 0.608 | 54.4% | 58.8% | +0.74% |

Each fold is weighted equally after averaging seeds within each model and fold. Mean excess return is per hypothetical decision relative to immediate sale. The full decision table also reports worst-window returns.

[Metrics and predictions](../results/metrics/price_jan2020/) ? [PNG and PDF figures](../results/figures/price_jan2020/) ? [Experimental report](../results/reports/price_jan2020/experimental_report.md)

### Forecast-based ESPP decisions

Across the seven development folds, Ridge led mean excess return (+1.50%) and beat both Immediate Sell and Always Hold in three folds. Kronos-mini zero-shot led decision ROC-AUC (0.666). No forecasting strategy consistently beat both fixed policies. The original classifier and price validation windows overlap, but differences in features and model selection prevent an objective-only comparison. [Decision analysis, figures, and final evaluation protocol](../results/reports/price_jan2020/decision_analysis.md)
