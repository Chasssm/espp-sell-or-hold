# Deep Learning-Based Sell-or-Hold Decision Support for Employee Stock Purchase Plans (ESPP): A Study of MRVL, GEV, and Cross-Stock Generalization

University of Toronto graduate Applied Deep Learning course project. We will study whether historical market data can support sell-or-hold decisions for an employee's ESPP position while controlling investment risk.

The configurable daily data panel includes MRVL, GEV, and semiconductor and energy or industrial peers. Phase 2 prepares chronological inputs for within-stock, pooled, and held-out stock experiments. The sell-or-hold label and execution assumptions remain TBD.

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
