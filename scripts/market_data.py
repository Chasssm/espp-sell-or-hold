"""Cache daily snapshots and print availability. Run as python -m scripts.market_data."""

import argparse
from pathlib import Path

import yaml

from src.data.interfaces import load_ohlcv, snapshot_paths
from src.data.market import snapshot_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = config["data"]
    snapshots = snapshot_paths(data)
    histories = load_ohlcv(data, refresh=args.refresh)
    for ticker, bars in histories.items():
        valid = bars["close"].notna()
        print(f"{ticker} {bars.index[0].date()} {bars.index[-1].date()} {valid.sum()} valid, {(~valid).sum()} missing")
        print(f"  {snapshots[ticker]} sha256={snapshot_sha256(snapshots[ticker])}")
    for name, symbol in data.get("context", {}).items():
        column = next(iter(histories.values()))[f"{name}_close"]
        print(f"context {name} ({symbol}): {column.notna().sum()} sessions with a value")
        snapshot = snapshots[symbol.strip().upper()]
        print(f"  {snapshot} sha256={snapshot_sha256(snapshot)}")


if __name__ == "__main__":
    main()
