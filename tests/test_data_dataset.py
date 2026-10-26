"""CarinthiaDataset on the synthetic set: shapes, label mapping, border crop, channels."""
from __future__ import annotations

import csv

import numpy as np
import pytest
import torch
from PIL import Image

from semdefect import NUM_CLASSES
from semdefect.data import CarinthiaDataset, build_transforms, make_splits


def test_len_and_shape_default_transform(synthetic_root, synthetic_csv):
    ds = CarinthiaDataset(synthetic_csv, synthetic_root)
    assert len(ds) == 192
    x, y = ds[0]
    assert x.dtype == torch.float32
    assert x.shape == (3, 64, 60)  # 4 px cropped from the right
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert isinstance(y, int)


def test_label_mapping_is_zero_based(synthetic_csv, synthetic_root):
    ds = CarinthiaDataset(synthetic_csv, synthetic_root)
    raw = {r["file_name"]: int(r["label"]) for r in csv.DictReader(open(synthetic_csv))}
    assert set(ds.labels) == set(range(NUM_CLASSES))
    for i in range(0, len(ds), 37):
        assert ds.labels[i] == raw[ds.file_names[i]] - 1
    counts = ds.class_counts()
    assert counts == {0: 40, 1: 8, 2: 30, 3: 30, 4: 4, 5: 80}


def test_crop_removes_black_border(synthetic_csv, synthetic_root):
    cropped = CarinthiaDataset(synthetic_csv, synthetic_root, channels=1, crop_right_px=4)
    raw = CarinthiaDataset(synthetic_csv, synthetic_root, channels=1, crop_right_px=0)
    for i in (0, 100, len(raw) - 1):
        x_raw, _ = raw[i]
        x_crop, _ = cropped[i]
        assert x_raw.shape == (1, 64, 64)
        assert x_crop.shape == (1, 64, 60)
        # raw: last column is (near) black; cropped: last column carries real texture
        assert x_raw[0, :, -1].max() < 0.1
        assert x_crop[0, :, -1].mean() > 0.3
        assert x_crop[0, :, -1].min() > 0.1


def test_channels_replicated(synthetic_csv, synthetic_root):
    ds3 = CarinthiaDataset(synthetic_csv, synthetic_root, channels=3)
    ds1 = CarinthiaDataset(synthetic_csv, synthetic_root, channels=1)
    x3, y3 = ds3[5]
    x1, y1 = ds1[5]
    assert y3 == y1
    assert x3.shape[0] == 3 and x1.shape[0] == 1
    assert torch.equal(x3[0], x3[1]) and torch.equal(x3[1], x3[2])
    assert torch.allclose(x3[0], x1[0])


def test_transforms_resize_and_normalize(synthetic_csv, synthetic_root):
    train_t, eval_t = CarinthiaDataset.default_transforms(image_size=96)
    ds = CarinthiaDataset(synthetic_csv, synthetic_root, transform=eval_t)
    x, _ = ds[0]
    assert x.shape == (3, 96, 96)
    assert x.min() < 0  # ImageNet normalization pushes values below zero
    ds_train = CarinthiaDataset(synthetic_csv, synthetic_root, transform=train_t)
    assert ds_train[0][0].shape == (3, 96, 96)
    t1 = build_transforms(32, train=False, channels=1)
    assert CarinthiaDataset(synthetic_csv, synthetic_root, transform=t1, channels=1)[0][0].shape == (1, 32, 32)


def test_split_file_filters_rows(synthetic_csv, synthetic_root, tmp_path):
    out = tmp_path / "splits.json"
    d = make_splits(synthetic_csv, seed=42, out_json=out)
    sizes = {}
    for s in ("train", "val", "test"):
        ds = CarinthiaDataset(synthetic_csv, synthetic_root, split_file=out, split=s)
        assert set(ds.file_names) == set(d[s])
        sizes[s] = len(ds)
    assert sum(sizes.values()) == 192
    with pytest.raises(KeyError):
        CarinthiaDataset(synthetic_csv, synthetic_root, split_file=out, split="nope")


def test_rejects_bad_label(tmp_path):
    img_dir = tmp_path / "data" / "images"
    img_dir.mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8), np.uint8), mode="L").save(img_dir / "a.jpg")
    p = tmp_path / "data" / "carinthia.csv"
    p.write_text("image_path,file_name,label\ndata/images/a.jpg,a.jpg,7\n")
    with pytest.raises(ValueError):
        CarinthiaDataset(p, tmp_path)
