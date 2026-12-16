# Final experimental design

## Scope and research questions

This within-stock study uses MRVL only.

1. Do the locally trained MLP and 1D CNN improve on Immediate Sell, Buy and Hold, and Logistic Regression?
2. How does zero-shot Kronos-mini compare with those local baselines on the same windows?
3. Does predictor-only fine-tuning improve Kronos-mini over its zero-shot checkpoint?

## Data and features

The frozen daily Yahoo Finance snapshot covers January 2, 2020 through November 30, 2026. The chronological split boundaries are 2020-01-01, 2025-01-01, 2025-09-01, and 2026-12-01, with each ending boundary exclusive. Training, validation, and test have 1,159, 145, and 294 eligible windows. Each feature window includes 60 sessions ending at decision close. The local models use adjusted-close daily returns, distance from the 20-session adjusted-close mean, 20-session return volatility, intraday range relative to close, and open-to-close return. Standardization is fitted on eligible training windows only and frozen for later splits. Incomplete windows and targets reaching the next split boundary are excluded. Earlier observed bars can warm up later splits.

## Target and metrics

Let `t` denote the decision session and `d(s)` the cash dividend entitlement at session `s`. For one split-normalized share:

- `W_sell = open(t + 1) + d(t + 1)`.
- `W_hold = close(t + 20) + sum(d(s), s = t + 1 through t + 20)`.
- `D = W_hold / W_sell - 1`. The target is HOLD when `D > 0`, otherwise SELL.

The already-owned lot receives the execution-session ex-date dividend under both actions. Execution uses Yahoo's split-normalized prices, and cash interest, transaction costs, and taxes are zero. [Yahoo adjustment methodology](https://help.yahoo.com/kb/SLN28256.html)

We report accuracy, precision, recall, F1, and ROC-AUC, with HOLD positive. Undefined precision, recall, and F1 are recorded as zero. Single-class ROC-AUC is unavailable. Local classifiers use a HOLD probability threshold of 0.5, except that the CNN holds when its HOLD probability is at or above the median of its own scores on the previous 120 decision dates (`evaluation.trailing_median`). The results in [Final results](final_results.md) predate that rule and used 0.5 for the CNN as well. Kronos uses its raw return score for ROC-AUC and predicts HOLD for a strictly positive score. Mean excess return averages realized (D) for HOLD decisions and zero for SELL decisions across all windows.

## Model specifications

| Model | Architecture or rule | Fitting and selection |
|---|---|---|
| Immediate Sell | Always SELL at the next open | Fixed |
| Buy and Hold | Always HOLD through the horizon close | Fixed |
| Logistic Regression | Binary linear logit over 300 flattened standardized inputs | scikit-learn, seed 42, maximum 2,000 iterations. Validation ROC-AUC selected (C=0.01) from `[0.01, 0.1, 1, 10]`. |
| MLP | 300 inputs, hidden layers of 64 and 32 with ReLU, one output logit | Adam at 0.001, batch 32, binary cross-entropy with logits, seed 42. Up to 50 epochs with validation-loss patience 10. Best epoch 1 of 11. |
| 1D CNN | Five input channels, width-3 convolutions with 32 and 64 filters, ReLU, global average pooling, one logit | Same supervised settings as MLP. Best epoch 10 of 20. |
| Kronos-mini zero-shot | Official 4.1M-parameter autoregressive predictor and Tokenizer-2k | Frozen model and tokenizer. |
| Kronos-mini fine-tuned | Same predictor and frozen tokenizer | Native two-token cross-entropy on the 20-session suffix after prefix-only normalization. AdamW at 1e-5, batch 16, seed 42, up to 10 epochs with validation-loss patience 3. Best epoch 3 of 6. |

The MLP and CNN were trained from scratch with BenchStreet as an architectural reference. Both Kronos runs use the same 60 raw OHLCV bars, future session timestamps, and model-native amount proxy and window normalization. Inference uses CUDA, seed 42, batch 8, five sampled paths averaged by the predictor, temperature 1.0, top-p 0.9, top-k 0, clipping at 5, and maximum context 2,048. The score is predicted final close divided by predicted next open minus one. [BenchStreet](https://github.com/puffinsoft/benchstreet), [pinned Kronos source](https://github.com/shiyu-coder/Kronos/tree/67b630e67f6a18c9e9be918d9b4337c960db1e9a)

Validation informed logistic regularization and checkpoint selection. The primary test used frozen settings and checkpoints, with exact validation-matched recovery of the prior logistic fit from the original training inputs. The [final results](final_results.md) document that recovery, the complete tables, and pretraining provenance limitations.
