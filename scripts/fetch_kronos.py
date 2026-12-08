"""Fetch only the pinned official Kronos code, model, and tokenizer."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj

import yaml


def asset_paths(config: dict) -> tuple[Path, Path, Path]:
    """Return revision-specific directories for source, model, and tokenizer."""
    root = Path(config["asset_dir"])
    return tuple(root / config[key] for key in ("source_revision", "model_revision", "tokenizer_revision"))


def fetch(config: dict) -> None:
    """Cache upstream artifacts with the source license intact."""
    source, model, tokenizer = asset_paths(config)
    revision = config["source_revision"]
    downloads = {
        source: (
            f"https://raw.githubusercontent.com/shiyu-coder/Kronos/{revision}",
            ("LICENSE", "model/__init__.py", "model/kronos.py", "model/module.py"),
        ),
        model: (
            f"https://huggingface.co/{config['model_id']}/resolve/{config['model_revision']}",
            ("config.json", "model.safetensors", "README.md"),
        ),
        tokenizer: (
            f"https://huggingface.co/{config['tokenizer_id']}/resolve/{config['tokenizer_revision']}",
            ("config.json", "model.safetensors", "README.md"),
        ),
    }
    for root, (url, names) in downloads.items():
        for name in names:
            destination = root / name
            if destination.is_file():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                with urlopen(f"{url}/{name}", timeout=60) as response, temporary.open("wb") as handle:
                    copyfileobj(response, handle)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"Cached {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/kronos.yaml"))
    args = parser.parse_args()
    fetch(yaml.safe_load(args.config.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
