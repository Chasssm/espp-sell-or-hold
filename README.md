# Deep Learning-Based Sell-or-Hold Decision Support for Employee Stock Purchase Plans (ESPP): A Study of MRVL, GEV, and Cross-Stock Generalization

University of Toronto graduate Applied Deep Learning course project. We will study whether historical market data can support sell-or-hold decisions for an employee's ESPP position while controlling investment risk.

## Project scope

- **Decision** — Evaluate whether daily market data can help employees decide whether to sell an eligible ESPP lot or keep holding it. Compare outcomes using the same execution, cash, and lot assumptions.
- **Stocks** — MRVL and GEV are the primary case studies. The configurable peer panel includes NVDA, AMD, AVGO, and QCOM in semiconductors, and ETN, PWR, NEE, and VST in energy and industrials.
- **Generalization** — Evaluate models within each target stock, across pooled stocks, and on held-out stocks. In held-out experiments, exclude the test ticker from model fitting, preprocessing fit, and validation.
- **Comparisons** — Use immediate sell and buy-and-hold as strategy benchmarks. Planned models include logistic regression, a BenchStreet-inspired MLP and 1D-CNN trained from scratch, and Kronos-mini in zero-shot and fine-tuned modes. Kronos-small is optional.

## Experiment workflow

1. **Configure and cache data.** Set ticker groups, date boundaries, and the random seed in [experiment.yaml](configs/experiment.yaml). Download daily OHLCV and corporate-action data with yfinance, validate the bars, and cache each request locally. Exclude GEV's pre-listing observations from the research panel.
2. **Build causal inputs.** Construct each input window using data available by the decision-session close. Provisional defaults are 60 trading sessions of input, a 20-session outcome horizon, and seed 42.
3. **Split and preprocess.** Use chronological training, validation, and test periods. Purge examples whose outcome windows cross a split boundary, fit preprocessing on eligible training windows only, and verify checkpoint cutoff evidence before fixing the primary test period.
4. **Define the target and fit models.** Choose between the proposed terminal excess-return and drawdown-adjusted targets. Train the classifiers, evaluate pretrained Kronos zero-shot, and compare it with a fine-tuned version using the same forecast-to-score rule.
5. **Evaluate and backtest.** Compare models on common eligible ticker-date pairs. Report accuracy, precision, recall, F1, and ROC-AUC, then compare cumulative return, Sharpe ratio, and maximum drawdown against the two strategy benchmarks.

Data caching, causal windows, chronological splits, and leakage tests are implemented. The target definition, execution assumptions, model training, and backtesting remain pending. [Experiment design](docs/experiment_design.md)

## Local setup

The lock files target Windows x64 and Python 3.12.5. From the repository root, create the local virtual environment if needed:

```powershell
python --version
python -m venv .venv
```

### Windows with an NVIDIA GPU

Check the driver with `nvidia-smi`. The GPU lock uses the PyTorch 2.14.1 wheel with the bundled CUDA 12.6 runtime. This configuration was verified on an RTX 3070 Ti Laptop GPU with NVIDIA driver 566.07 and requires no separate CUDA Toolkit. [Official PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

```powershell
nvidia-smi
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

### Windows with CPU only

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu-lock.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.version.cuda is None"
```

### Verify either setup

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, use a Python 3.12 virtual environment and install from `requirements.txt` with a PyTorch build for your platform.


## Market data

Run from the repository root to cache the configured daily snapshots and print availability.

    .\.venv\Scripts\python.exe -m scripts.market_data

Use --refresh to replace snapshots deliberately. Tickers, dates, and feature windows are set in configs/experiment.yaml.

## Project layout

- `configs/` holds the experiment template.
- `src/` holds the data, feature, model, training, evaluation, backtesting, and utility interfaces.
- `notebooks/`, `scripts/`, and `tests/` hold exploration, command-line entry points, and tests.
- `data/`, `results/`, and `checkpoints/` hold local experiment artifacts.
- `docs/` holds the [experimental design](docs/experiment_design.md) and [literature review](docs/literature_review.md).
