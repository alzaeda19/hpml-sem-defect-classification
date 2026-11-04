"""Data workstream: Carinthia dataset loading, label mapping, border crop, and splits.

Shared contract (docs/CONVENTIONS.md): labels 1..6 in carinthia.csv map to 0..5 here and
nowhere else; images are grayscale and replicated to 3 channels by default; splits are
produced once by `make_splits` and consumed everywhere via `--split-file`.
"""
from .dataset import IMAGENET_MEAN, IMAGENET_STD, CarinthiaDataset, build_transforms
from .splits import load_split, make_splits

__all__ = [
    "CarinthiaDataset",
    "build_transforms",
    "make_splits",
    "load_split",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
]
