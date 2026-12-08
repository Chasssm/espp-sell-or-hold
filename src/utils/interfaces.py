"""Interfaces for configuration, random seeds, and device selection."""

from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    """Read an experiment YAML file and validate its structure."""
    # TODO: Validate ticker groups and required settings for executable runs.
    raise NotImplementedError


def seed_random_generators(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    # TODO: Define and document deterministic settings for CPU and GPU runs.
    raise NotImplementedError


def resolve_device(preference: str) -> str:
    """Resolve auto, cpu, or cuda to an available PyTorch device."""
    # TODO: Detect CUDA availability and validate explicit device requests.
    raise NotImplementedError
