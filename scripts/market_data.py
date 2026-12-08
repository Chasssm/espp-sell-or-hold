"""Cache daily snapshots and print availability. Run as python -m scripts.market_data."""

import argparse
from pathlib import Path

import yaml

from src.data.interfaces import load_ohlcv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for ticker, bars in load_ohlcv(config["data"], refresh=args.refresh).items():
        valid = bars["close"].notna()
        print(f"{ticker} {bars.index[0].date()} {bars.index[-1].date()} {valid.sum()} valid, {(~valid).sum()} missing")


if __name__ == "__main__":
    main()
