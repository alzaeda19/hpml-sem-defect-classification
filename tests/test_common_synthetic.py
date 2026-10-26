import csv

from PIL import Image


def test_synthetic_dataset_shape(synthetic_root, synthetic_csv):
    rows = list(csv.DictReader(open(synthetic_csv)))
    assert len(rows) == 192
    labels = sorted({int(r["label"]) for r in rows})
    assert labels == [1, 2, 3, 4, 5, 6]
    assert sum(1 for r in rows if r["label"] == "5") == 4
    assert sum(1 for r in rows if r["label"] == "2") == 8
    im = Image.open(synthetic_root / rows[0]["image_path"])
    assert im.mode == "L" and im.size == (64, 64)
