"""CarinthiaDataset: the one place where raw CSV rows become (tensor, label) pairs.

Facts this module depends on (docs/DATASET_NOTES.md):
- carinthia.csv has columns image_path, file_name, label with label in 1..6.
- Images are grayscale JPEGs. Defect classes 1 to 5 carry a 3 px black border on the right
  edge, class 6 ("no defect") a 2 px border. The border width leaks the label, so every image
  is cropped by `crop_right_px` columns (default 4, which is wider than either border) before
  any transform runs. Benchmarks must use the same crop.
- carinthia.csv in the real archive is semicolon-delimited with CRLF line endings; the
  synthetic generator writes commas. `read_csv_rows` detects the delimiter from the header.
- Nothing here assumes a native image size.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from semdefect import CLASS_NAMES, NUM_CLASSES

# timm / DINOv2 backbones were pretrained with these statistics.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Channel-averaged values for the channels=1 case.
GRAY_MEAN = (0.449,)
GRAY_STD = (0.226,)

CSV_COLUMNS = ("image_path", "file_name", "label")
RAW_LABELS = tuple(range(1, NUM_CLASSES + 1))


def raw_to_index(raw_label: int) -> int:
    """Map a carinthia.csv label (1..6) to the model index (0..5)."""
    raw_label = int(raw_label)
    if raw_label not in RAW_LABELS:
        raise ValueError(f"label {raw_label} is outside the expected range 1..{NUM_CLASSES}")
    return raw_label - 1


def detect_delimiter(header_line: str) -> str:
    """Return ';' or ',' for a carinthia.csv header line.

    The real Zenodo 10715190 archive writes `image_path;file_name;label` (semicolons, CRLF);
    the synthetic generator writes commas. The delimiter is chosen as the candidate that
    splits the header into fields containing every required column. Raises ValueError with
    the header it saw when neither candidate yields image_path, file_name and label.
    """
    header = header_line.strip().lstrip("﻿")
    found: dict[str, list[str]] = {}
    for delim in (";", ","):
        fields = [h.strip() for h in header.split(delim)]
        found[delim] = fields
        if all(c in fields for c in CSV_COLUMNS):
            return delim
    best = max(found.values(), key=len)
    missing = [c for c in CSV_COLUMNS if c not in best]
    raise ValueError(f"CSV header {header!r} does not contain the required columns {list(CSV_COLUMNS)} "
                     f"with either ';' or ',' as delimiter (missing {missing})")


def read_csv_rows(csv_path: Path | str) -> list[dict]:
    """Read carinthia.csv and return rows with keys image_path, file_name, label (int, raw 1..6).

    The delimiter (';' in the real archive, ',' in the synthetic set) is detected from the
    header line; a UTF-8 BOM and CRLF line endings are tolerated. Rows are returned sorted by
    file_name so that every consumer sees the same order regardless of how the CSV was written.
    """
    csv_path = Path(csv_path)
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        header_line = f.readline()
        if not header_line.strip():
            raise ValueError(f"{csv_path} is empty or has a blank header line")
        try:
            delim = detect_delimiter(header_line)
        except ValueError as e:
            raise ValueError(f"{csv_path}: {e}") from None
        f.seek(0)
        reader = csv.DictReader(f, delimiter=delim)
        reader.fieldnames = [h.strip() for h in (reader.fieldnames or [])]
        rows = []
        for i, r in enumerate(reader, start=2):
            if not any((v or "").strip() for v in r.values() if isinstance(v, str)):
                continue  # tolerate blank lines
            try:
                label = int(r["label"])
            except (TypeError, ValueError):
                raise ValueError(f"{csv_path} line {i}: label {r.get('label')!r} is not an integer") from None
            rows.append({
                "image_path": r["image_path"].strip(),
                "file_name": r["file_name"].strip(),
                "label": label,
            })
    rows.sort(key=lambda r: r["file_name"])
    return rows


def build_transforms(image_size: int, train: bool, channels: int = 3) -> Callable:
    """Standard train / eval torchvision pipelines with ImageNet normalization.

    The input to the transform is a PIL image that has already been border-cropped and
    channel-replicated by the dataset. Train augmentation is deliberately mild: defects are
    usually centered (DATASET_NOTES), so flips are safe but large crops are not.
    """
    from torchvision import transforms as T

    if channels == 3:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif channels == 1:
        mean, std = GRAY_MEAN, GRAY_STD
    else:
        raise ValueError("channels must be 1 or 3")
    ops: list = [T.Resize((image_size, image_size))]
    if train:
        ops += [T.RandomHorizontalFlip(p=0.5), T.RandomVerticalFlip(p=0.5)]
    ops += [T.ToTensor(), T.Normalize(mean=mean, std=std)]
    return T.Compose(ops)


class CarinthiaDataset(Dataset):
    """Carinthia SEM defect dataset.

    Args:
        csv_path: path to carinthia.csv.
        root: directory that `image_path` in the CSV is relative to (the one containing `data/`).
        split_file: JSON written by `make_splits`. When None, the whole CSV is used.
        split: "train" | "val" | "test" | "all". Ignored when split_file is None.
        transform: callable applied to the (cropped, channel-replicated) PIL image. Defaults
            to torchvision ToTensor, which yields float32 in [0, 1].
        channels: 3 replicates the grayscale image to RGB (backbones expect it); 1 keeps it.
        crop_right_px: number of rightmost columns removed from every image. 0 disables the
            crop (only for diagnostics; training with 0 lets the model read the label off the
            border).

    Returns `(image_tensor[C,H,W] float32, label_int)` with label in 0..5.
    """

    def __init__(
        self,
        csv_path: Path | str,
        root: Path | str,
        split_file: Optional[Path | str] = None,
        split: str = "train",
        transform: Optional[Callable] = None,
        channels: int = 3,
        crop_right_px: int = 4,
    ) -> None:
        if channels not in (1, 3):
            raise ValueError("channels must be 1 or 3")
        if crop_right_px < 0:
            raise ValueError("crop_right_px must be >= 0")
        self.csv_path = Path(csv_path)
        self.root = Path(root)
        self.split = split
        self.channels = channels
        self.crop_right_px = crop_right_px
        self.transform = transform
        self.class_names: Sequence[str] = CLASS_NAMES

        rows = read_csv_rows(self.csv_path)
        if split_file is not None and split != "all":
            with open(split_file) as f:
                split_dict = json.load(f)
            if split not in split_dict:
                raise KeyError(f"split {split!r} not in {split_file}; keys: {sorted(split_dict)}")
            keep = set(split_dict[split])
            rows = [r for r in rows if r["file_name"] in keep]
            missing = keep - {r["file_name"] for r in rows}
            if missing:
                raise ValueError(f"{len(missing)} file names in split {split!r} are not in the CSV, "
                                 f"for example {sorted(missing)[:3]}")
        self.rows = rows
        self.file_names = [r["file_name"] for r in rows]
        self.labels = [raw_to_index(r["label"]) for r in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def class_counts(self) -> dict[int, int]:
        """Number of images per model label 0..5 (every class present, possibly with 0)."""
        c = Counter(self.labels)
        return {k: int(c.get(k, 0)) for k in range(NUM_CLASSES)}

    def load_image(self, index: int) -> Image.Image:
        """Open, crop the right border, and replicate channels. No resize, no normalization."""
        path = self.root / self.rows[index]["image_path"]
        with Image.open(path) as im:
            im = im.convert("L")
        if self.crop_right_px:
            w, h = im.size
            if self.crop_right_px >= w:
                raise ValueError(f"crop_right_px={self.crop_right_px} is not smaller than width {w}")
            im = im.crop((0, 0, w - self.crop_right_px, h))
        if self.channels == 3:
            im = im.convert("RGB")
        return im

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        im = self.load_image(index)
        if self.transform is not None:
            x = self.transform(im)
        else:
            arr = np.asarray(im, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = arr[None, :, :]
            else:
                arr = arr.transpose(2, 0, 1)
            x = torch.from_numpy(np.ascontiguousarray(arr))
        if not torch.is_tensor(x):
            raise TypeError("transform must return a torch.Tensor")
        return x.float(), int(self.labels[index])

    @classmethod
    def default_transforms(cls, image_size: int, channels: int = 3) -> tuple[Callable, Callable]:
        """(train_transform, eval_transform) for `image_size` with ImageNet normalization."""
        return (build_transforms(image_size, train=True, channels=channels),
                build_transforms(image_size, train=False, channels=channels))
