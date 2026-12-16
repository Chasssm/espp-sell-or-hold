# Final results

## Dataset and protocol

The final study uses Marvell Technology (NASDAQ: MRVL) only. It uses a frozen Yahoo Finance snapshot of 1,737 daily bars from January 2, 2020 through November 30, 2026, including OHLCV, adjusted close, dividends, and split records. Each example uses 60 observed sessions and a 20-session outcome horizon. The frozen settings are documented in [Experiment design](experiment_design.md).

| Split | Inclusive start | Exclusive end | Eligible windows | SELL | HOLD |
|---|---|---|---:|---:|---:|
| Training | 2020-01-01 | 2025-01-01 | 1,159 | 475 | 684 |
| Validation | 2025-01-01 | 2025-09-01 | 145 | 78 | 67 |
| Primary test | 2025-09-01 | 2026-12-01 | 294 | 125 | 169 |

The first and last eligible test decisions were September 2, 2025 and October 30, 2026. The final outcome ended November 30, 2026. Models shared the same decision dates and realized labels within each evaluation split. Training-only scaling and split-boundary purging kept supervised outcomes out of earlier partitions. Kronos received future session dates and historical prices through the decision close.

## Decision rule used for these results

Every local model in the tables below used a fixed 0.5 HOLD-probability cutoff. The CNN's trailing-median rule, now the default in all configs, was chosen afterwards with walk-forward validation on the training and validation periods only; its test results have not been run yet and will be reported separately, as a second look at the test set.

## Complete validation results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Mean excess return |
|---|---:|---:|---:|---:|---:|---:|
| Immediate Sell | 0.538 | 0.000 | 0.000 | 0.000 | 0.500 | 0.00% |
| Buy and Hold | 0.462 | 0.462 | 1.000 | 0.632 | 0.500 | -4.03% |
| Logistic Regression | 0.600 | 0.605 | 0.388 | 0.473 | 0.676 | 0.16% |
| MLP | 0.559 | 0.526 | 0.448 | 0.484 | 0.562 | 0.16% |
| 1D CNN | 0.710 | 0.727 | 0.597 | 0.656 | 0.708 | 2.66% |
| Kronos-mini zero-shot | 0.421 | 0.365 | 0.343 | 0.354 | 0.348 | -3.00% |
| Kronos-mini fine-tuned | 0.366 | 0.346 | 0.418 | 0.378 | 0.344 | -3.78% |

## Complete primary test results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Mean excess return |
|---|---:|---:|---:|---:|---:|---:|
| Immediate Sell | 0.425 | 0.000 | 0.000 | 0.000 | 0.500 | 0.00% |
| Buy and Hold | 0.575 | 0.575 | 1.000 | 0.730 | 0.500 | 8.18% |
| Logistic Regression | 0.469 | 0.570 | 0.314 | 0.405 | 0.544 | 2.35% |
| MLP | 0.592 | 0.635 | 0.680 | 0.657 | 0.536 | 8.38% |
| 1D CNN | 0.585 | 0.885 | 0.320 | 0.470 | 0.627 | 3.22% |
| Kronos-mini zero-shot | 0.452 | 0.547 | 0.278 | 0.369 | 0.466 | 2.04% |
| Kronos-mini fine-tuned | 0.541 | 0.596 | 0.627 | 0.611 | 0.525 | 6.76% |

HOLD is the positive class. Mean excess return is the arithmetic average across decision windows relative to Immediate Sell. The zero values for undefined precision, recall, or F1 follow the documented implementation convention.

## Research questions

1. **Do locally trained deep models improve on traditional baselines?** On test, the MLP had higher accuracy and mean excess return than both Logistic Regression and the two constant strategies. The CNN had the highest ROC-AUC of all seven models, 0.627 versus 0.544 for Logistic Regression, but its mean excess return of 3.22% was below Buy and Hold's 8.18%. Buy and Hold also had the highest test F1. The MLP's mean excess return exceeded Buy and Hold by only 0.20 percentage points. Neither result establishes a reliable economic advantage.
2. **How does zero-shot Kronos compare with the local models?** Zero-shot Kronos trailed Logistic Regression, the MLP, and the CNN on test accuracy, ROC-AUC, and mean excess return. Its validation ROC-AUC was 0.348 and its test ROC-AUC was 0.466. The result concerns the pinned checkpoint and this price-only decision rule on MRVL.
3. **Does fine-tuning improve Kronos?** On test, fine-tuning raised accuracy from 45.2% to 54.1%, ROC-AUC from 0.466 to 0.525, and mean excess return from 2.04% to 6.76%. Its test precision, recall, and F1 also improved. Its validation accuracy, ROC-AUC, and mean excess return fell. The benefit therefore appeared on the test period and did not carry across both periods.

**Validation-to-test takeaway.** The CNN led validation on accuracy, ROC-AUC, and mean excess return, and retained the test ROC-AUC lead. The MLP led test accuracy and mean excess return. HOLD prevalence rose from 46.2% to 57.5%, while Buy and Hold's mean excess return moved from −4.03% to +8.18%. The ranking depended on the metric and period.

## Logistic regression reconstruction

Phase 3 recorded the MRVL snapshot hash, configuration, validation scores, and selected regularization, but the original fitted coefficients were not saved. Phase 7 verified that the Phase 3 and Phase 7 snapshot hashes and relevant configuration fields matched. It rebuilt the original 1,159 training windows, fit the original scaler on those training windows, and refit only the fixed logistic specification with `C=0.01`, seed `42`, and `max_iter=2000`. There was no new hyperparameter selection.

All 145 saved validation probabilities matched with a recorded maximum absolute difference of zero. Validation classes and all six metrics also matched. Only then was the saved reconstruction scored on the 294 test windows. The `phase7_logistic_regression.npz` checkpoint stores coefficients, intercept, class order, feature order, and preprocessing parameters. The Phase 7 manifest records the verification and checkpoint hash.

## Limitations

- The study uses one stock, one historical snapshot, and one chronological primary test period. The 20-session outcomes overlap, and the reported point estimates have no uncertainty intervals.
- Results represent hypothetical lot decisions. Cash interest, transaction costs, and taxes were set to zero. ESPP acquisition terms, trading restrictions, position sizing, and portfolio capital accounting were outside scope.
- The cached vendor series can be revised. Observed sessions serve as the calendar, and point-in-time corporate-action adjustments were not independently verified. The Kronos decision score excludes forecast dividends, while realized labels include dividends.
- The Kronos paper reports a family-level cutoff through June 2024, preceding validation and test. Exact artifact cutoffs and MRVL membership in pretraining are unverified. Part of validation predates the July 1, 2025 public release, making that comparison retrospective. [Kronos paper](https://arxiv.org/html/2508.02739v1), [model release history](https://huggingface.co/NeoQuasar/Kronos-mini/commits/main)

## Report and presentation artifacts

The figure and table copies under `results/report/` are a local report bundle. The links below point to the canonical outputs tracked in Git.

| Use | Artifact |
|---|---|
| Full metrics | [Test comparison](../results/metrics/phase7_test_comparison.csv), [validation versus test](../results/metrics/phase7_validation_vs_test.csv), [confusion matrix counts](../results/metrics/phase7_confusion_matrices.csv) |
| Main presentation charts | [Accuracy](../results/figures/phase7_accuracy.png), [ROC-AUC](../results/figures/phase7_roc_auc.png), [mean excess return](../results/figures/phase7_mean_excess_return.png), [confusion matrices](../results/figures/phase7_confusion_matrices.png) |
| Methods and diagnostics | [Label distribution](../results/figures/phase4_label_distribution.png), [MLP and CNN losses](../results/figures/phase4_loss_curves.png), [Kronos fine-tuning losses](../results/figures/phase6_kronos_losses.png), [Kronos forecast comparison](../results/figures/phase6_kronos_example.png) |
| Audit trail | [Test predictions](../results/predictions/phase7_test_predictions.csv), [snapshot and checkpoint manifest](../results/metrics/phase7_manifest.yaml) |
