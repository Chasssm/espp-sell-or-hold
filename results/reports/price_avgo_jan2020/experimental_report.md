# AVGO terminal-close walk-forward benchmark

## Dataset and methodology

The benchmark used the local January 2020 AVGO snapshot with SHA-256 `a8149fa41908d221c02207c546cf51150a8e8184fdbc72892f3b781ac8e7d623`. The snapshot contains 1,737 daily bars from January 2, 2020 through November 30, 2026. Model preparation used bars before September 1, 2025 only. The exact snapshot was verified before processing.

Every forecast targets the close 20 sessions ahead using a 60-session historical window. Local regressors use six features and training-only scaling of features and log-ratio targets. Kronos consumes raw OHLCV and known future session timestamps, then returns the terminal close of the mean of five sampled paths. Each fine-tune starts from the same pretrained predictor with a frozen tokenizer. Each fold uses an earlier six-month inner validation period for checkpoint selection and purges boundary-crossing outcomes.

The audit verified 7 folds, 196 model–fold–seed records, 21,784 predictions, and 35 fine-tuned checkpoints. Prediction keys and realized terminal closes matched within each fold, and all stored metrics were recomputed.

## Tables and figures

- [Table A: aggregate forecasts](../../metrics/price_avgo_jan2020/table_a_forecast_aggregate.csv)
- [Table B: per-fold forecast errors](../../metrics/price_avgo_jan2020/table_b_forecast_by_fold.csv)
- [Table C: Kronos deltas and runtime](../../metrics/price_avgo_jan2020/table_c_kronos_by_fold.csv) and [counts of improved folds](../../metrics/price_avgo_jan2020/table_c_kronos_improvements.csv)
- [Table D: folds after the reported pretraining cutoff](../../metrics/price_avgo_jan2020/table_d_post_reported_cutoff.csv)
- [Table E: secondary decisions](../../metrics/price_avgo_jan2020/table_e_decisions.csv)
- [Audited predictions with realized outcomes](../../metrics/price_avgo_jan2020/audited_predictions.csv)
- [Seed SD within each fold](../../metrics/price_avgo_jan2020/within_fold_seed_sd.csv) and [descriptive regime diagnostics](../../metrics/price_avgo_jan2020/regime_diagnostics.csv)

Tables first average seeds within each model and fold, then weight folds equally. Fold SD is the sample standard deviation of the fold means. Seed SD is the mean of the sample standard deviations within folds, with blanks for deterministic baselines. Fold-level RMSE is averaged across folds and differs from a single pooled RMSE. MAPE, directional accuracy, hold rate, and return columns are fractions. Table C uses fine-tuned minus zero-shot deltas. Table E shows both mean fold worst-window return and the minimum across all folds and seeds.

| Model | MAE (USD) | RMSE (USD) | MAPE | Log-ratio MSE | Directional accuracy |
|---|---:|---:|---:|---:|---:|
| Random Walk | 10.549 | 13.705 | 8.11% | 0.01238 | 37.66% |
| Drift | 10.079 | 13.091 | 8.10% | 0.01153 | 62.34% |
| Ridge | 10.417 | 13.463 | 8.34% | 0.01204 | 59.36% |
| MLP | 10.505 | 13.587 | 8.42% | 0.01237 | 57.46% |
| 1D CNN | 10.568 | 13.606 | 8.35% | 0.01220 | 61.06% |
| LSTM | 10.190 | 13.277 | 8.25% | 0.01194 | 60.51% |
| Kronos Zero-shot | 11.554 | 14.986 | 8.54% | 0.01452 | 49.91% |
| Kronos Fine-tuned | 11.976 | 14.884 | 9.28% | 0.01481 | 55.79% |

Each figure is available as a PNG and PDF.

- Aggregate MAE [PNG](../../figures/price_avgo_jan2020/aggregate_price_mae.png) · [PDF](../../figures/price_avgo_jan2020/aggregate_price_mae.pdf)
- Aggregate RMSE [PNG](../../figures/price_avgo_jan2020/aggregate_price_rmse.png) · [PDF](../../figures/price_avgo_jan2020/aggregate_price_rmse.pdf)
- Aggregate log-ratio MSE [PNG](../../figures/price_avgo_jan2020/aggregate_log_mse.png) · [PDF](../../figures/price_avgo_jan2020/aggregate_log_mse.pdf)
- Per-fold error [PNG](../../figures/price_avgo_jan2020/per_fold_forecast_errors.png) · [PDF](../../figures/price_avgo_jan2020/per_fold_forecast_errors.pdf)
- Kronos comparison [PNG](../../figures/price_avgo_jan2020/kronos_zero_shot_vs_fine_tuned.png) · [PDF](../../figures/price_avgo_jan2020/kronos_zero_shot_vs_fine_tuned.pdf)
- 2025 terminal closes [PNG](../../figures/price_avgo_jan2020/terminal_close_2025.png) · [PDF](../../figures/price_avgo_jan2020/terminal_close_2025.pdf)
- Forecast error distributions [PNG](../../figures/price_avgo_jan2020/forecast_error_distribution.png) · [PDF](../../figures/price_avgo_jan2020/forecast_error_distribution.pdf)
- Seed variability [PNG](../../figures/price_avgo_jan2020/forecast_seed_variability.png) · [PDF](../../figures/price_avgo_jan2020/forecast_seed_variability.pdf)

## Findings

- **Kronos versus local models.** The best local MAE is 10.079 USD (Drift). Kronos zero-shot and fine-tuned MAEs are 11.554 and 11.976 USD. Table A gives the other error measures.
- **Fine-tuning.** Lower MAE in 4/7 folds, lower RMSE in 4/7, lower log-ratio MSE in 4/7, and higher directional accuracy in 5/7. The per-fold signs and magnitudes are in Table C.
- **LSTM and market conditions.** LSTM beat MLP on MAE in 3/7 folds and CNN in 4/7. Among folds with a positive average realized 20-session log change, the corresponding counts are 3 and 3 of 6. Among negative-change folds they are 0 and 1 of 1. These are descriptive fold groupings.
- **Random Walk.** The most frequent challenger beat it on MAE in 5/7 folds (Drift, 1D CNN). The aggregate MAE leader was Drift.
- **Metric sensitivity.** Dollar MAE ranking: Drift, LSTM, Ridge, MLP, Random Walk, 1D CNN, Kronos Zero-shot, Kronos Fine-tuned. Log-ratio MSE ranking: Drift, LSTM, Ridge, 1D CNN, MLP, Random Walk, Kronos Zero-shot, Kronos Fine-tuned. The measures weight price levels and large misses differently.
- **After the reported cutoff.** The two eligible folds are 2024H2 and January–August 2025. The MAE leader was LSTM and the log-ratio MSE leader was Drift. This is a sensitivity comparison, since exact checkpoint and tokenizer cutoffs and AVGO membership are unverified.
- **Seed sensitivity.** Across stochastic models, mean within-fold MAE SD ranged from 0.164 USD (LSTM) to 0.545 USD (1D CNN). Kronos fine-tuned variability reflects paired training and inference seeds.

## Computational cost

The 35 Kronos fine-tunes recorded 441.2 seconds in total. The 70 Kronos inference passes recorded 399.6 seconds. Captured device settings were cpu for local networks and mps for Kronos. These timings exclude local model fits, initialization outside the timed regions, and output and reporting overhead.

## Interpretation and limitations

Performance changes across folds are consistent with non-stationary market conditions. The sample is too small to isolate regime effects, and the training sets differ across folds. Limited stock-specific training data, the difference between a native token loss and terminal dollar error, and error accumulation in 20 autoregressive steps are plausible explanations for Kronos results. The benchmark does not isolate those effects from the differences between direct forecasts and multi-step forecasts.

Twenty-session windows overlap. Repeated seeds reuse the same realized market paths. The reported variability is descriptive and supplies neither independent observations nor significance tests. Several local choices were made on development folds. The primary test dates were excluded from model preparation. The full-fold Kronos result is retrospective because five folds may overlap the paper’s reported pretraining period, and public model release also follows part of the post-cutoff period.

For cross-industry evaluation, predefine tickers and splits, pin each vendor snapshot, preserve a Random Walk benchmark, and report per-stock scores with an equal-stock average. A held-out-stock design can keep target securities out of fitting and selection. Time-blocked comparisons would better reflect the dependence induced by overlapping targets.

The decision rule and realized economic outcome use different comparison prices. The forecast rule uses the known decision close. The realized outcome uses next-open sale and dividends. Decision returns are secondary hypothetical lot outcomes under the existing cost and tax assumptions.

Pretraining evidence: [Kronos paper](https://arxiv.org/html/2508.02739v1) and [Kronos-mini public checkpoint history](https://huggingface.co/NeoQuasar/Kronos-mini/commits/main).
