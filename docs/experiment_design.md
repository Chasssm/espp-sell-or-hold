# Experiment design

## Research questions

Can daily market data improve employee sell-or-hold decisions over immediate sell and buy-and-hold? Compare logistic regression, an MLP and a 1D-CNN trained from scratch, and zero-shot versus fine-tuned Kronos-mini. Kronos-small zero-shot and fine-tuned are optional. Measure both within-stock performance and transfer to a stock held out of fitting and validation.

## Data and proposed periods

Use the configured daily Yahoo Finance snapshots for MRVL and GEV, semiconductor peers NVDA, AMD, AVGO and QCOM, and energy and industrial peers ETN, PWR, NEE and VST. The provisional seed is 42 and the windows use 60 input sessions and a 20-session outcome horizon. All three are configurable.

| Partition | Inclusive start | Exclusive end |
|---|---|---|
| Training | 2020-01-01 | 2025-01-01 |
| Validation | 2025-01-01 | 2025-09-01 |
| Primary test | 2025-09-01 | 2026-12-01 |

These are calendar boundaries. Session assignment uses each ticker's observed daily bars. The Kronos paper reports pretraining through June 2024. The primary dates are provisional until the model and tokenizer revisions and their cutoffs are verified. Confirm that any optional checkpoint also qualifies before including it in the primary comparison. [Kronos paper](https://arxiv.org/html/2508.02739v1)

GEV began regular-way trading on 2024-04-02. The raw Yahoo snapshot includes earlier when-issued dates, which the pipeline excludes from the research panel. GEV contributes fewer training observations after listing, feature warm-up, the input window, and horizon purging. Report sample counts by ticker, compare with and without peer pooling, and report GEV separately. Never fill in pre-listing observations. [GE Vernova investor FAQ](https://www.gevernova.com/investors/faq)

## Pipeline and leakage controls

- Cache each exact ticker and date request. Retain Yahoo's OHLCV, adjusted close, dividends, and splits. Yahoo's historical OHLC may already be split-normalized. Never apply split ratios a second time to that series.
- Use adjusted-close ratios for close-based returns and relative price features, and same-bar OHLC ratios for intraday shape. Keep the provider fields for later execution and dividends accounting. A historical Yahoo snapshot can be revised and does not establish point-in-time adjustment provenance. Record snapshot dates and hashes before experiments, and validate corporate-action conventions against known events before implementing a ledger.
- Treat conflicting duplicates and impossible bars as errors. Preserve internal gaps and exclude affected windows. The default research calendar is the union of observed sessions for this US panel. Supply an authoritative session index when checking single-ticker histories or gaps shared by the whole panel.
- The input window ends at decision-session close. Future endpoints record the last session used by an outcome. Drop windows whose endpoint reaches the next split or whose required bars are missing. Later splits can use already observed history for warm-up. Fit pooled standardization only on eligible training windows.
- In within-stock runs, fit and validate on that ticker. In transfer runs, exclude the held-out ticker from training, scaler fit, and validation. In pooled runs, report per-ticker metrics and their macro average. Peer inclusion is a methodological choice subject to possible selection and survivorship bias.

## Candidate sell-or-hold labels

Let t be the decision close, e the first executable session after t, and H the configured horizon in trading sessions. Let W_hold(s) and W_sell(s) be the value at session s of identical starting lots under holding through s and selling at e with proceeds carried in cash. Both require explicit execution, dividend, cash, friction, and tax conventions. Define D(s) = W_hold(s) / W_sell(s) - 1. Label 1 denotes Hold in both candidates. These are proposals.

| Candidate | Mathematical rule | Advantages and limitations |
|---|---|---|
| Terminal excess return | Hold iff D(t + H) > τ, where τ is a preset margin above immediate sell. | Simple and comparable to a terminal forecast. Sensitive to the endpoint, and ignores intervening drawdown. |
| Drawdown-adjusted excess return | Let MDD = max over e ≤ u ≤ v ≤ t + H of [1 - W_hold(v) / W_hold(u)]. Hold iff D(t + H) - λ × MDD > τ, with λ ≥ 0. | Penalizes downside along the path and connects to employee concentration risk. λ changes class balance and requires a rationale. Forecast-based scoring requires a forecast path and careful uncertainty treatment. |

A return-only research variant could use an adjusted-close return and cash benchmark under an explicit close-to-close assumption. An executable backtest requires separately defined fills, lot eligibility, basis, taxes, and treatment at the end of the test. Strategy, margin, penalty, and execution convention remain TBD.

## Fair model evaluation

Align classifiers and Kronos scores by ticker, decision timestamp, horizon and eligible outcome dates. Supply Kronos with only observed input bars and known future session timestamps. For strict zero-shot, freeze the forecast-to-score mapping before MRVL or GEV tuning. If mapping scores to event probabilities, evaluate the event on each sampled future path before averaging. Report a validation-calibrated mapping separately. Freeze all model choices before opening the test outcomes.

Report accuracy, precision, recall, F1 and ROC-AUC on continuous scores where defined, per ticker and as a macro average. Compare cumulative return, Sharpe ratio, and maximum drawdown against immediate sell and buy-and-hold using the same executable timestamps, cash flows and holdings. For uncertainty, account for overlapping 20-session outcomes with time-blocked comparisons.
