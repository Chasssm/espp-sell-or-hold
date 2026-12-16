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

**SOX peer training.** `configs/experiment_sox_peers.yaml` is an opt-in variant of the extended-history config that adds 27 semiconductor peers as a `peers` ticker group: the other members of the PHLX Semiconductor Sector index (SOX) in a September 2024 list, without QRVO and WOLF, whose histories Yahoo no longer serves in full. MRVL stays the only scored stock. `scripts.run_baselines` then reports three settings: `within` (fit on MRVL only), `pooled` (fit on MRVL and the peers) and `held_out` (fit on the peers only). Each setting fits its own scaler on its own training windows. Early stopping uses MRVL's validation windows when MRVL is in training, and the peers' when it is held out, so a held-out MRVL never shapes training. With more than one setting, checkpoints and loss files carry the setting name, for example `checkpoints/phase4_pooled_cnn1d.pt`. In walk-forward validation over seven half-year folds and five seeds, pooled training raised the CNN's mean ROC-AUC on MRVL from 0.55 to 0.72 (better in 5 of 7 folds and for every seed) and its mean excess return from 0.8% to 1.1%, but did not help the MLP (ROC-AUC 0.59 either way, return 1.3% to 0.6%). On the single January–August 2025 validation period alone, pooling lowered the CNN's ROC-AUC from 0.88 to 0.82 and its mean excess return from 2.2% to −3.9%, matching the 2025 fold of the walk-forward test, where pooling also lost return. A CNN trained on the peers only (`held_out`) still reached ROC-AUC 0.84 on MRVL in that period. The peers are a 2024 snapshot and lean toward survivors, and same-day moves of chip stocks are correlated, so 28 stocks add much less than 28 times the information. `scripts.run_final_test` still scores only the frozen MRVL-only models. Download the data with `python -m scripts.market_data --config configs/experiment_sox_peers.yaml`.

**CNN decision rule.** With the fixed 0.5 cutoff, the CNN held almost every window because its score level drifts with the HOLD rate of its training years. All configs therefore set `evaluation.trailing_median` for `cnn1d`: it holds when its HOLD probability is at or above the median of its own scores on the previous 120 decision dates. Those scores need features but no outcomes, so the rule uses no future information. `scripts.run_baselines` and `scripts.run_final_test` both read the rule from the configuration, so validation and test use the same rule; the other models keep the fixed cutoff. In walk-forward validation it raised the CNN's mean excess return from about −0.1% to +0.8% (better in 5 of 7 folds, single seed and 5-seed average alike) and did not help the MLP. The published results in `results/` predate the rule; their frozen configuration in `results/metrics/phase4_manifest.yaml` has no `trailing_median` entry, so `scripts.run_final_test` still reproduces them with the fixed cutoff. To rerun the original setup from a config, set `trailing_median.models: []`.

The canonical outputs remain under `results/metrics/`, `results/predictions/`, and `results/figures/`. The curated local report bundle is under `results/report/`.
