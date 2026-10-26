"""Shared pytest fixtures. All tests must run on CPU with no network and no real data."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    """A tiny synthetic Carinthia-shaped dataset (192 images at 64 px)."""
    from semdefect.common.synthetic import make_synthetic_carinthia

    root = tmp_path_factory.mktemp("carinthia_synth")
    make_synthetic_carinthia(root, image_size=64, seed=0)
    return root


@pytest.fixture(scope="session")
def synthetic_csv(synthetic_root: Path) -> Path:
    return synthetic_root / "data" / "carinthia.csv"


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if _cuda_available():
        return
    skip = pytest.mark.skip(reason="CUDA not available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
