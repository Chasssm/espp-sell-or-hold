# MRVL forecasting and ESPP decision analysis

## Study design

This study reuses the audited January 2020 MRVL snapshot (SHA-256 `e617dda26b07c5bb040ca7264ae6412bf16151064fa7c5368e4fe99e1b23cd8b`). The eight models forecast the same 20th-session terminal closes from 60-session histories on 778 shared windows across seven development folds. The analysis checked all 196 model?fold?seed combinations against those windows and added two deterministic financial baselines. The seed mean is computed within each fold, followed by the equal-weight mean across folds. ?Worst window? in the aggregate tables is the mean of the per-seed, per-fold minima. The absolute minimum is reported separately in the decision table. [Forecast benchmark and audit](experimental_report.md)

## Forecast and execution definitions

Let C(t) and O(t) be split-normalized closing and opening prices, H = 20, and d(s) be the cash dividend entitlement on ex-date s. The lot is already owned at decision close t.

- **Terminal close forecast.** The fitted local regressors decode their standardized log-ratio output z as C_hat(t+H) = C(t) ? exp(mu_train + sigma_train ? z). Random Walk sets C_hat(t+H) = C(t). Drift applies the training mean log change. Kronos takes the arithmetic mean of the five decoded paths' day-20 closes.
- **Forecast return and decision.** The predicted simple return is C_hat(t+H) / C(t) ? 1. HOLD is selected only when this quantity is strictly positive. The continuous ranking score is its monotonic log transform, log[C_hat(t+H) / C(t)]. Immediate Sell and Always Hold use tied scores and fixed actions.
- **Realized label and return.** The next-open sale wealth is W_sell = O(t+1) + d(t+1). Horizon-close holding wealth is W_hold = C(t+H) + sum of d(s) from t+1 through t+H. D = W_hold / W_sell ? 1. The realized optimal label is HOLD when D > 0, otherwise SELL. Strategy excess return is D on a HOLD prediction and zero on a SELL prediction.
- **Directional accuracy** is the fraction for which C_hat(t+H) > C(t) agrees with C(t+H) > C(t). **Decision accuracy** is the fraction for which the predicted action agrees with the realized optimal label. **ROC-AUC** equals the probability that a realized HOLD receives a higher score than a realized SELL, plus half the probability of a tie. HOLD is positive. Undefined precision, recall, and F1 use zero. Single-class AUC is undefined and would be omitted from the mean. Constant tied scores give AUC 0.5 when both classes are present.

The Yahoo snapshot retains split-normalized OHLC and separate adjusted close and action fields. Dividends are included once, the next-session ex-date entitlement is included under both actions, and recorded split ratios are not multiplied into already normalized prices. Fees, slippage, interest and taxes are zero in the simulator. The decision uses the observed close because the next open is unknown at that time. Overnight gaps and cash dividends can change which action is optimal. The realized direction and financial label disagreed on **41 of 778 windows (5.3%)**. Future openings enter only the realized outcome. Random Walk makes a flat forecast, so the strict zero threshold always triggers SELL even when its price error is small. [Label implementation](../../../src/features/labels.py)

## Results

| Model | MAE (USD) | RMSE (USD) | MAPE | Log-ratio MSE | Direction accuracy | Decision accuracy | ROC-AUC | Mean excess | Mean fold worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Immediate Sell | ? | ? | ? | ? | ? | 52.6% | 0.500 | +0.00% | +0.00% |
| Always Hold | ? | ? | ? | ? | ? | 47.4% | 0.500 | +0.73% | -23.86% |
| Random Walk | 7.21 | 9.15 | 11.55% | 0.0220 | 53.2% | 52.6% | 0.500 | +0.00% | +0.00% |
| Drift | 7.71 | 9.71 | 12.62% | 0.0242 | 46.8% | 47.4% | 0.500 | +0.73% | -23.86% |
| Ridge | 8.08 | 10.07 | 13.39% | 0.0258 | 50.1% | 50.1% | 0.563 | +1.50% | -23.02% |
| MLP | 8.13 | 10.07 | 13.50% | 0.0262 | 49.7% | 49.1% | 0.578 | +1.36% | -21.43% |
| 1D CNN | 9.59 | 11.62 | 15.76% | 0.0336 | 39.2% | 38.7% | 0.561 | -0.08% | -18.57% |
| LSTM | 8.05 | 9.92 | 13.16% | 0.0251 | 44.5% | 44.1% | 0.544 | +0.53% | -21.88% |
| Kronos Zero-shot | 7.74 | 9.89 | 12.09% | 0.0255 | 57.1% | 56.4% | 0.666 | +0.93% | -19.25% |
| Kronos Fine-tuned | 8.41 | 10.50 | 13.32% | 0.0279 | 54.7% | 54.4% | 0.608 | +0.74% | -22.26% |

### What the results support

1. **Forecasting error and decision quality diverged.** Random Walk led MAE, RMSE and log-ratio MSE but matched Immediate Sell's zero excess return. Ridge ranked fifth on MAE and first on mean excess return. Across the eight model averages, the descriptive Spearman correlation between MAE and excess return was +0.071. This small model-level comparison is descriptive.
2. **LSTM improved forecast errors over the other local neural architectures.** It beat MLP and CNN on MAE in five folds each and had lower aggregate MAE, RMSE and log-ratio MSE than both. Its +0.53% mean excess return was below MLP's +1.36% and above CNN's ?0.08%. MLP also led LSTM on decision accuracy and ROC-AUC.
3. **Zero-shot Kronos ranked decisions better, while Ridge earned more in this simulation.** Zero-shot led directional accuracy (57.1%), decision accuracy (56.4%) and ROC-AUC (0.666). Its +0.93% excess return exceeded Always Hold's +0.73% on the aggregate, but trailed Ridge (+1.50%) and MLP (+1.36%). Ranking and hit rate do not weight payoffs by size.
4. **Fine-tuning had a mixed downstream effect.** It raised recall from 62.0% to 68.9% and F1 from 0.535 to 0.559, and increased the HOLD rate from 47.3% to 58.8%. Accuracy, ROC-AUC and mean excess return fell. Fine-tuned excess return exceeded zero-shot in only two folds. Fine-tuning also raised forecast MAE and RMSE.
5. **No model consistently beat both financial benchmarks.** Ridge led average return and beat both in 3/7 folds. MLP and both Kronos variants beat both in 2/7 each, as did LSTM despite its lower aggregate mean. CNN beat both in 0/7. Drift matched Always Hold on this dataset. The per-fold signs and rankings varied. [Fold-level returns](../../metrics/price_jan2020/decision_per_fold.csv), [strict win counts against each baseline](../../metrics/price_jan2020/decision_fold_wins.csv)
6. **The two folds after the reported June 2024 cutoff changed rankings.** Ridge led forecast MAE and log-ratio MSE, and led mean excess return (+4.69%) ahead of MLP (+4.53%) and Always Hold (+2.66%). Zero-shot and fine-tuned Kronos fell to 0.406 and 0.384 ROC-AUC and +0.20% and +1.36% excess return. The exact checkpoint and tokenizer cutoffs and MRVL membership in pretraining remain unverified. Public weights became available during the 2025 fold, so historical deployability of the earlier decisions cannot be assumed. [Post-cutoff decisions](../../metrics/price_jan2020/decision_post_cutoff.csv), [Kronos paper](https://arxiv.org/html/2508.02739v1)

## Classification versus forecasting

The historical MLP and CNN classifier validation run and the price run use the same byte-pinned January 2020 MRVL snapshot, 60-session lookback, 20-session horizon, split-normalized prices, dividend-aware realized labels, and next-open execution benchmark. All **145** shared January?August 2025 validation dates, endpoint dates, execution dates, labels, and realized excess returns match.

A comparison that isolates the training objective is currently unavailable. The historical classifiers used five features and one seed, fit on data ending before January 2025, and used the January?August dates for checkpoint selection. The price fold added relative volume, used five seeds, fit on data ending before July 2024, and selected checkpoints on July?December 2024 before scoring January?August 2025. The classifier uses a 0.5 probability cutoff, while the forecast uses a positive price move. Metric definitions match for the realized decision checks, but a single selected validation split and a seed-then-fold average estimate different quantities. The original Kronos models already forecast OHLCV and used predicted next open as their decision reference. They are not direct binary classifiers. [Historical manifest](../../metrics/phase4_manifest.yaml), [price manifest](../../metrics/price_jan2020/manifest.yaml)

The minimum controlled follow-up is to fit an MLP and CNN under each objective using identical pinned data, six features, architectures, split boundaries, seeds, and training budgets, with checkpoint selection confined to the same inner validation windows and fixed rules declared for each output type. Compare both approaches on the same untouched windows. An additional aligned ranking comparison can separate score quality from the effects of the fixed decision rules. No unmatched historical test comparison is used here.

## Robustness and proposed final evaluation

Market non-stationarity, limited stock-specific data, and the difference between terminal forecast error and one-sided decision payoff are plausible reasons for the fold variation. Autoregressive errors may compound over 20 steps, while direct prediction targets the terminal price. The benchmark does not isolate these mechanisms, and the single ticker limits generalization. Overlapping outcomes and repeated seeds are dependent, so these point estimates establish neither significance nor causal superiority.

Freeze the eight architectures, hyperparameters, seeds, 60/20 horizon, feature and adjustment definitions, early stopping protocol, and strict positive forecast decision rule before evaluating. Use the same pinned snapshot and synchronized dates for all models. Keep fitting and checkpoint selection before the evaluation boundary, purge crossing outcomes, and measure uncertainty using paired time blocks that account for the 20-session overlap. Record provenance and score every eligible date once under the frozen protocol.

The local snapshot ends November 30, 2026. The September 2025?November 2026 period has already been examined in the original project. There is no verified genuinely unseen evaluation period in the available snapshot. A future prospectively held-out snapshot with enough subsequent sessions would support a fresh evaluation. If one is unavailable, a fixed retrospective replay on the previously exposed period can be labeled explicitly and reported separately from development folds. No final-test run was performed here.

## Conclusion

Some forecast models, particularly Ridge and MLP, improved average hypothetical lot returns over the two fixed policies in these development folds. The strongest price and decision-ranking models did not lead in return, and no approach showed a consistent advantage across folds. The evidence supports evaluating forecast and decision objectives separately. It does not establish a reliable ESPP benefit for deep learning over classical forecasting and simple policies.

## Reproduction and figures

Run `python -B -m scripts.analyze_price_decisions` from the repository root to regenerate tables and plots from the audited predictions without fitting models. The [aggregate decision table](../../metrics/price_jan2020/decision_aggregate.csv), [per-fold decision table](../../metrics/price_jan2020/decision_per_fold.csv), [per-seed decision table](../../metrics/price_jan2020/decision_per_seed.csv), [joint table](../../metrics/price_jan2020/decision_joint.csv), and [execution-gap counts](../../metrics/price_jan2020/decision_execution_gap.csv) contain the full-precision values.

- Decision accuracy [PNG](../../figures/price_jan2020/decision_accuracy.png) ? [PDF](../../figures/price_jan2020/decision_accuracy.pdf)
- ROC-AUC [PNG](../../figures/price_jan2020/decision_roc_auc.png) ? [PDF](../../figures/price_jan2020/decision_roc_auc.pdf)
- Mean excess return [PNG](../../figures/price_jan2020/decision_mean_excess_return.png) ? [PDF](../../figures/price_jan2020/decision_mean_excess_return.pdf)
- Worst-window excess return [PNG](../../figures/price_jan2020/decision_worst_window_excess_return.png) ? [PDF](../../figures/price_jan2020/decision_worst_window_excess_return.pdf)
- Per-fold financial performance [PNG](../../figures/price_jan2020/decision_financial_by_fold.png) ? [PDF](../../figures/price_jan2020/decision_financial_by_fold.pdf)
- MAE versus excess return [PNG](../../figures/price_jan2020/decision_mae_vs_excess_return.png) ? [PDF](../../figures/price_jan2020/decision_mae_vs_excess_return.pdf)
- Kronos decision comparison [PNG](../../figures/price_jan2020/decision_kronos_by_fold.png) ? [PDF](../../figures/price_jan2020/decision_kronos_by_fold.pdf)
