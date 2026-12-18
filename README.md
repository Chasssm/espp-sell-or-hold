# ESPP Sell-or-Hold Decision Support for Marvell Technology (MRVL)

University of Toronto graduate Applied Deep Learning course project. This MRVL-only study compares seven approaches to deciding whether to sell an existing ESPP lot at the next open or hold it for 20 trading sessions.

## Methodology

Daily Yahoo Finance observations were formed into 60-session windows. The chronological split yielded 1,159 training, 145 validation, and 294 test windows. Feature scaling was fitted on training windows only, and outcome windows crossing a split boundary were purged. HOLD means the dividend-aware terminal wealth from holding exceeds the wealth from selling at the next open. All models share the same evaluation dates and labels.

The seven approaches are Immediate Sell, fixed-horizon Buy and Hold, Logistic Regression, an MLP, a 1D CNN, Kronos-mini zero-shot, and Kronos-mini fine-tuned. [Architectures, settings, data splits, and metrics](docs/experiment_design.md)

## Primary test results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Mean excess return |
|---|---:|---:|---:|---:|---:|---:|
| Immediate Sell | 0.425 | 0.000 | 0.000 | 0.000 | 0.500 | 0.00% |
| Buy and Hold | 0.575 | 0.575 | 1.000 | 0.730 | 0.500 | 8.18% |
| Logistic Regression | 0.469 | 0.570 | 0.314 | 0.405 | 0.544 | 2.35% |
| MLP | 0.592 | 0.635 | 0.680 | 0.657 | 0.536 | 8.38% |
| 1D CNN | 0.585 | 0.885 | 0.320 | 0.470 | 0.627 | 3.22% |
| Kronos-mini zero-shot | 0.452 | 0.547 | 0.278 | 0.369 | 0.466 | 2.04% |
| Kronos-mini fine-tuned | 0.541 | 0.596 | 0.627 | 0.611 | 0.525 | 6.76% |

These results used a fixed 0.5 HOLD-probability cutoff for every local model. The CNN now uses a trailing-median decision rule by default (see below); its test results under that rule have not been run yet.

The CNN led test ROC-AUC. The MLP had the highest accuracy and mean excess return, with a 0.20 percentage-point return advantage over Buy and Hold in this period. Fine-tuning improved Kronos on test but weakened its validation ROC-AUC and mean excess return. Mean excess return is per decision relative to Immediate Sell. The windows overlap, and costs and taxes are excluded. [Complete validation results, findings, and limitations](docs/final_results.md)

## Optional technical indicators

Logistic Regression, the MLP, and the 1D CNN can also take technical indicators as extra inputs: RSI, MACD, 50- and 200-day moving-average distances, average true range, one-year range position, and four Futu-style chart indicators. `configs/experiment_ta.yaml` adds the six standard indicators to the five base features on the same training, validation, and test windows. The primary results above use the five base features only. [Indicators, settings, and how to run them](docs/technical_indicators.md)

## Price models

After the project presentation, the models were also built to predict the stock price instead of a HOLD/SELL class: every model forecasts MRVL's close 20 trading days after the decision day, and holds when the forecast is above that day's close. Random walk, drift and ridge baselines are compared with the MLP, the 1D CNN and an LSTM on the same input (the five base features plus relative volume), in a single validation period and in walk-forward validation over seven half-year periods. No model forecast the price better than assuming it would not change; the networks rank windows better than chance. The HOLD/SELL pipeline and its results above are unchanged.

```powershell
.\.venv\Scripts\python.exe -m scripts.run_price_models
.\.venv\Scripts\python.exe -m scripts.walk_forward_price --plan configs/price_walk_forward.yaml
```

[Label, models, data, outputs, results, and how the settings were chosen](docs/price_models.md)

## January 2020 price forecasting benchmark

The completed eight-model MRVL study forecasts the close 20 sessions ahead over seven walk-forward development folds. Random Walk led mean MAE ($7.21), RMSE ($9.15), and log-ratio MSE (0.0220). Kronos-mini zero-shot led directional accuracy (57.1%) and downstream decision ROC-AUC (0.666), with 56.4% decision accuracy, a 47.3% HOLD rate, and +0.93% mean per-window excess return. Ridge had the highest mean excess return (+1.50%). The sample windows overlap, and these development results do not provide an independent final-test estimate. The earlier June 2019 price experiment and the original binary classification test are separate studies.

[Eight-model tables and methodology](docs/price_models.md#january-2020-eight-model-results) ? [Metrics](results/metrics/price_jan2020/) ? [Figures](results/figures/price_jan2020/) ? [Full report](results/reports/price_jan2020/experimental_report.md)


### Forecast-based ESPP decisions

Across the seven development folds, Ridge led mean excess return (+1.50%) and beat both Immediate Sell and Always Hold in three folds. Kronos-mini zero-shot led decision ROC-AUC (0.666). No forecasting strategy consistently beat both fixed policies. The original classifier and price validation windows overlap, but differences in features and model selection prevent an objective-only comparison. [Decision analysis, figures, and final evaluation protocol](results/reports/price_jan2020/decision_analysis.md)

### Second company: Broadcom (AVGO)

The same eight-model benchmark and decision analysis, repeated on AVGO with no setting changed. AVGO rose in six of seven folds: Drift led the forecast errors, no model beat Always Hold (+4.13% per window), the 1D CNN ranked windows best (ROC-AUC 0.586), and Kronos had the highest errors. [AVGO decision analysis and MRVL comparison](results/reports/price_avgo_jan2020/decision_analysis.md) · [Benchmark report](results/reports/price_avgo_jan2020/experimental_report.md)

## Environment

The recorded run used Windows x64, Python 3.12.5, PyTorch 2.14.1+cu126, and an NVIDIA RTX 3070 Ti Laptop GPU. From the repository root in PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-kronos.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use `requirements-cpu-lock.txt` for a CPU-only setup. The reported neural and Kronos run manifests select CUDA. The exact market snapshots, downloaded source assets, and checkpoint files stay local. The reported metrics, manifests, predictions, and figures are tracked in results/.

## Reproduction commands

The following commands describe the historical run in order, from the repository root. The market-data command reuses an existing snapshot. A new vendor download can differ from the recorded hash. The baseline and fine-tuning commands perform training and can replace their corresponding local outputs.

```powershell
.\.venv\Scripts\python.exe -m scripts.market_data
.\.venv\Scripts\python.exe -m scripts.run_baselines --config configs/experiment.yaml
.\.venv\Scripts\python.exe -m scripts.run_baselines --with-neural
.\.venv\Scripts\python.exe -m scripts.fetch_kronos
.\.venv\Scripts\python.exe -m scripts.run_kronos
.\.venv\Scripts\python.exe -m scripts.run_kronos --fine-tune configs/kronos_finetune.yaml
.\.venv\Scripts\python.exe -m scripts.run_final_test
.\.venv\Scripts\python.exe -m scripts.complete_logistic_test
```

With the original Phase 3–6 artifacts available, the final-test command scores the six directly available frozen models. The completion command reconstructs only the original fixed logistic fit, verifies exact validation agreement, saves its coefficients and scaler, and adds its results to the final charts and tables. [Reconstruction and artifact index](docs/final_results.md#logistic-regression-reconstruction)

`configs/experiment.yaml` records the SHA-256 digest of the shared MRVL snapshot. Loading a snapshot with a different digest stops with an error instead of silently producing different numbers, and every new download writes a `.provenance.json` record (download time, yfinance version, digest) beside the CSV. `configs/experiment_extended_history.yaml` downloads from June 2019 so the rolling features are warmed up by the first 2020 session. Its training split then starts on 2020-01-02 instead of 2020-04-27 and includes the February–March 2020 crash.

`configs/experiment_vix.yaml` is an opt-in variant of the extended-history config that adds `log_vix`, the log of the CBOE Volatility Index close, as a sixth feature. `data.context` loads `^VIX` with its own snapshot digest and joins its close to MRVL by session date (a missing session takes the last earlier close); it is never a training ticker. In walk-forward validation over seven half-year folds, `log_vix` raised ROC-AUC for both networks and roughly halved the average worst loss, but lowered mean excess return because the models held less often, so it is a risk-versus-return option rather than the default. Download its data with `python -m scripts.market_data --config configs/experiment_vix.yaml`.

**CNN decision rule.** With the fixed 0.5 cutoff, the CNN held almost every window because its score level drifts with the HOLD rate of its training years. All configs therefore set `evaluation.trailing_median` for `cnn1d`: it holds when its HOLD probability is at or above the median of its own scores on the previous 120 decision dates. Those scores need features but no outcomes, so the rule uses no future information. `scripts.run_baselines` and `scripts.run_final_test` both read the rule from the configuration, so validation and test use the same rule; the other models keep the fixed cutoff. In walk-forward validation it raised the CNN's mean excess return from about −0.1% to +0.8% (better in 5 of 7 folds, single seed and 5-seed average alike) and did not help the MLP. The published results in `results/` predate the rule; their frozen configuration in `results/metrics/phase4_manifest.yaml` has no `trailing_median` entry, so `scripts.run_final_test` still reproduces them with the fixed cutoff. To rerun the original setup from a config, set `trailing_median.models: []`.

The canonical outputs remain under `results/metrics/`, `results/predictions/`, and `results/figures/`. The curated local report bundle is under `results/report/`.
