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

The canonical outputs remain under `results/metrics/`, `results/predictions/`, and `results/figures/`. The curated local report bundle is under `results/report/`.
