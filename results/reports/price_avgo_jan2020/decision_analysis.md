# AVGO forecasting and ESPP decision analysis

## Study design

This is the January 2020 MRVL study ([MRVL decision analysis](../price_jan2020/decision_analysis.md)) repeated on Broadcom (AVGO), a direct competitor of MRVL, after the presentation feedback asked how the models work on another company. Everything except the ticker is unchanged: the same eight models, settings, seven development folds, five seeds, 60-session histories, 20-session terminal-close target, strict positive-forecast HOLD rule, and the same two fixed policies (Immediate Sell and Always Hold). No setting was tuned on AVGO.

The AVGO snapshot (`v1_AVGO_2020-01-01_2026-12-01.csv`, SHA-256 `a8149fa41908d221c02207c546cf51150a8e8184fdbc72892f3b781ac8e7d623`) is the unchanged 2020-onward rows of the pinned June 2019 AVGO snapshot, matching how the MRVL January 2020 snapshot relates to its June 2019 snapshot. Its provenance file records the source digest. AVGO split 10:1 in July 2024. Prices are split-normalized and every feature and training target is a ratio, so the split creates no jump. AVGO trades at a different price level from MRVL, so dollar MAE and RMSE are not comparable across the two stocks: compare MAPE, log-ratio MSE, and the decision metrics.

The audit passed with the same counts as MRVL: 7 folds, 196 model–fold–seed records, 21,784 predictions on 778 shared windows, and 35 verified fine-tuned checkpoints. Kronos ran on an Apple GPU (MPS) instead of CUDA, so Kronos results are not bit-identical to what a CUDA run would give. The forecast and decision definitions are those of the MRVL analysis. The realized direction and the financial label disagreed on 30 of 778 windows (3.9%). [Forecast benchmark and audit](experimental_report.md)

## Results

| Model | MAE (USD) | MAPE | Log-ratio MSE | Direction accuracy | Decision accuracy | ROC-AUC | HOLD rate | Mean excess | Mean fold worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Immediate Sell | – | – | – | – | 38.1% | 0.500 | 0% | +0.00% | +0.00% |
| Always Hold | – | – | – | – | 61.9% | 0.500 | 100% | +4.13% | -14.59% |
| Random Walk | 10.55 | 8.11% | 0.0124 | 37.7% | 38.1% | 0.500 | 0% | +0.00% | +0.00% |
| Drift | 10.08 | 8.10% | 0.0115 | 62.3% | 61.9% | 0.500 | 100% | +4.13% | -14.59% |
| Ridge | 10.42 | 8.34% | 0.0120 | 59.4% | 58.5% | 0.515 | 82.4% | +3.65% | -12.52% |
| MLP | 10.51 | 8.42% | 0.0124 | 57.5% | 56.9% | 0.518 | 80.9% | +3.32% | -13.22% |
| 1D CNN | 10.57 | 8.35% | 0.0122 | 61.1% | 60.9% | 0.586 | 92.2% | +3.86% | -14.59% |
| LSTM | 10.19 | 8.25% | 0.0119 | 60.5% | 60.0% | 0.537 | 94.7% | +3.77% | -14.54% |
| Kronos Zero-shot | 11.55 | 8.54% | 0.0145 | 49.9% | 49.6% | 0.542 | 40.3% | +1.91% | -9.67% |
| Kronos Fine-tuned | 11.98 | 9.28% | 0.0148 | 55.8% | 55.0% | 0.507 | 67.7% | +2.98% | -13.30% |

### What the results support

1. **AVGO rose in six of the seven folds, and the trend decided the ranking.** The average realized 20-session log change was positive in every fold except 2022H1, and 62% of windows ended higher. Drift, which always forecasts the training trend, led MAE, MAPE and log-ratio MSE, and Random Walk ranked fifth. On MRVL, Random Walk led every forecast error. [Regime diagnostics](../../metrics/price_avgo_jan2020/regime_diagnostics.csv)
2. **No model beat Always Hold on average.** Always Hold earned +4.13% per window. The local models held 81–95% of the time and earned +3.32% to +3.86%: each SELL removed some gains in a rising market. Ridge beat both fixed policies in 3/7 folds, Kronos zero-shot in 2/7, and the other models in at most 1/7. [Fold-level returns](../../metrics/price_avgo_jan2020/decision_per_fold.csv), [win counts](../../metrics/price_avgo_jan2020/decision_fold_wins.csv)
3. **The 1D CNN ranked windows best.** Its ROC-AUC of 0.586 was the highest, and it was also among the best rankers on MRVL (0.561 in the January 2020 MRVL study). LSTM had the lowest forecast errors among the learned models (log-ratio MSE 0.0119), as on MRVL, where it led the local networks.
4. **Kronos did worse on AVGO than on MRVL.** Both Kronos variants had the highest forecast errors, and zero-shot direction accuracy fell to 49.9% (57.1% on MRVL). Zero-shot held only 40% of the time, so it had the mildest worst windows (-9.67%) but the lowest return of the forecasting models. Fine-tuning helped more than on MRVL: lower MAE in 4/7 folds and higher direction accuracy in 5/7, but it still trailed every local model.
5. **Lower forecast error went with higher return on AVGO.** The descriptive Spearman correlation between model MAE and mean excess return was -0.62 (+0.07 on MRVL). In a steady uptrend, forecasting the trend well and holding are the same thing.
6. **After the reported June 2024 Kronos cutoff (2024H2 and 2025),** Always Hold earned +5.28%, ahead of Ridge (+4.93%), LSTM (+4.61%) and the CNN (+4.58%). Kronos ROC-AUC fell to 0.449 (zero-shot) and 0.435 (fine-tuned). [Post-cutoff decisions](../../metrics/price_avgo_jan2020/decision_post_cutoff.csv)

## MRVL and AVGO together

| | MRVL | AVGO |
|---|---|---|
| Best forecast error | Random Walk | Drift |
| Typical error (MAPE, best model) | 11.6% | 8.1% |
| Best ROC-AUC | Kronos Zero-shot (0.666) | 1D CNN (0.586) |
| Best mean excess return | Ridge (+1.50%) | Always Hold / Drift (+4.13%) |
| Always Hold mean excess | +0.73% | +4.13% |
| Most folds beating both fixed policies | Ridge, 3/7 | Ridge, 3/7 |

On both stocks the models mostly learned the stock's trend. On MRVL, which moved up and down across folds, no model reliably beat the simple policies. On AVGO, which rose steadily, the models came close to buy-and-hold but did not beat it. Two stocks are not enough to generalize, and AVGO and MRVL are in the same industry and partly move together.

## Limitations

The limitations of the MRVL analysis apply unchanged: overlapping 20-session windows, repeated seeds on the same market paths, development folds only, and no final-test run. Settings were chosen on MRVL, which favors no model on AVGO but also means none was adapted to it. Kronos pretraining may include AVGO for five of the seven folds.

## Reproduction

```
python -m scripts.walk_forward_price --plan configs/price_walk_forward_kronos_avgo_jan2020.yaml
python -m scripts.report_price_benchmark results/local/price_walk_forward_kronos_avgo_jan2020
python -B -m scripts.analyze_price_decisions --metrics results/metrics/price_avgo_jan2020 --figures results/figures/price_avgo_jan2020
```

Kronos needs `requirements-kronos.txt` and the pinned assets from `python -m scripts.fetch_kronos`. The report step writes to the run's `report/` folder. Its CSV tables, `manifest.yaml`, `folds.csv` and `fold_coverage.csv` were copied to `results/metrics/price_avgo_jan2020/` and its figures to `results/figures/price_avgo_jan2020/`, as for MRVL.

The decision figures (accuracy, ROC-AUC, mean and worst-window excess return, returns by fold, MAE versus return, Kronos by fold) are in [results/figures/price_avgo_jan2020](../../figures/price_avgo_jan2020/) as PNG and PDF.
