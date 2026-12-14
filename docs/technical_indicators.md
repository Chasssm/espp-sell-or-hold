# Technical indicators

The learned models (Logistic Regression, the MLP, and the 1D CNN) can take technical indicators as extra input columns. Each indicator adds one value for every day in the model's 60-day input window. Indicators are opt-in: a model sees one only when its name is listed in the config's `features.names`.

## Indicators

**Standard.** Each one either looks further back than the 60-day window or summarizes it the way traders commonly do:

| Name | What it measures | Sessions before the first value |
|---|---|---:|
| `close_to_ma_50` | How far the price is above or below its 50-day average | 50 |
| `close_to_ma_200` | How far the price is above or below its 200-day average | 200 |
| `range_position_252` | Where the price sits between its lowest low (0) and highest high (1) over the past year | 252 |
| `atr_14` | Average daily price range over 14 days, including overnight gaps, as a fraction of the price | 15 |
| `rsi_14` | Share of the last 14 days' price movement that was upward, from 0 to 1 (RSI) | 15 |
| `ppo_12_26` | Gap between the 12-day and 26-day weighted average prices, as a fraction of the price (MACD divided by price) | 26 |

**Futu.** These four are adapted from user-supplied chart formulas in the TongDaXin style that Futu uses. Despite names like "big money" and "retail", they use only each day's open, high, low, and close. None measures trading volume or who is trading.

| Name | What it measures | Sessions before the first value |
|---|---|---:|
| `futu_big_money` | Oversold score: large when the day's low revisits its 30-day low after a run of falling lows, scaled by the 90-, 250-, and 500-day highs and lows | 593 |
| `futu_avar51` | Overbought score: nonzero when the day's high reaches its 33-day high. The supplied formula makes it zero or negative. | 35 |
| `futu_mm` | How far the close is below its 55-day high, as a percent of the 55-day range | 55 |
| `futu_retail` | A smoothed 34-day stochastic oscillator (the KDJ "J" line) | 43 |

The supplied Futu code produced 13 columns, and nine were dropped. Two are exact differences of other columns. Two are crossover flags that fire on only 2% of days. Four split `futu_avar51` or a second oversold score into rising and falling days, and that second score moves almost exactly with `futu_big_money`. To make the kept four usable as model inputs:

- A crash was fixed: a NumPy array was passed where a pandas Series was needed.
- Each value waits until its full lookback is available instead of using partial history.
- Undefined values remove the window instead of being filled with 0 or 50.
- The two scores with extreme outliers, `futu_big_money` and `futu_avar51`, are compressed with a signed logarithm so a few days cannot dominate.

Once warmed up, the four kept values match the supplied formulas exactly, apart from that compression. Code: [src/features/technical.py](../src/features/technical.py).

## No look-ahead

Every indicator uses only prices up to the decision day. Tests in [tests/test_technical.py](../tests/test_technical.py) check that changing later prices never changes earlier values, that each value stays empty until its full lookback is available, and that unknown feature names are rejected. As with the base features, the scaler is fitted on training windows only.

## Running the models with indicators

[configs/experiment_ta.yaml](../configs/experiment_ta.yaml) matches [configs/experiment.yaml](../configs/experiment.yaml) except for three settings:

- **Inputs:** the five base features plus the six standard indicators, 11 columns per day.
- **Price history:** starts in 2010 instead of 2020. The extra years only warm up the long indicators. The 200-day average and one-year range need about 1.3 years of history before the first 60-day window, and the optional Futu indicators need about 2.6.
- **Training start:** April 27, 2020, the first decision of the original run. Both configs therefore train, validate, and test on the same 1,159, 145, and 294 windows, so only the inputs differ.

To use the Futu indicators instead, or a different mix, edit `features.names` before running.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.market_data --config configs/experiment_ta.yaml
.\.venv\Scripts\python.exe -m scripts.run_baselines --config configs/experiment_ta.yaml --output results/local/ta --with-neural --checkpoints checkpoints/ta
```

The first command downloads the 2010–2026 MRVL snapshot. The second trains Logistic Regression, the MLP, and the 1D CNN and scores them on validation only. Its outputs go to `results/local/ta`, which git ignores, and its checkpoints to `checkpoints/ta`, so the recorded Phase 3 and 4 results and checkpoints are not overwritten. To compare with the base features on identical windows, run the same command with `features.names` cut to the first five.

## Limitations

- The validation period has only 145 decisions, about seven non-overlapping 20-day outcomes. Small changes to the training data or the device can move validation accuracy by several points.
- Validation also chooses Logistic Regression's regularization and the neural networks' stopping epoch, so validation scores are optimistic.
- Indicator periods are textbook defaults and were not tuned.
- The Futu formulas' fixed weights come from the original chart indicator and were not designed for MRVL.
