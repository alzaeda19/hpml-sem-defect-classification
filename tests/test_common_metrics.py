import numpy as np
import pytest

from semdefect.common.metrics import classification_report, confusion_matrix, macro_f1_drop


def test_confusion_matrix_basic():
    cm = confusion_matrix([0, 1, 2, 2], [0, 2, 2, 1], num_classes=3)
    assert cm.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 1]]


def test_report_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, size=300)
    p = np.where(rng.random(300) < 0.7, y, rng.integers(0, 6, size=300))
    r = classification_report(y, p, num_classes=6)
    assert abs(r.macro_f1 - sk.f1_score(y, p, average="macro", labels=list(range(6)))) < 1e-9
    assert abs(r.accuracy - sk.accuracy_score(y, p)) < 1e-9
    per = sk.f1_score(y, p, average=None, labels=list(range(6)))
    assert np.allclose(r.per_class_f1, per)


def test_report_handles_absent_class():
    r = classification_report([0, 0, 1], [0, 0, 1], num_classes=3)
    assert r.per_class_f1[2] == 0.0 and r.support[2] == 0
    assert r.accuracy == 1.0


def test_macro_f1_drop_in_points():
    assert macro_f1_drop(0.90, 0.885) == pytest.approx(1.5)


def test_label_range_validation():
    with pytest.raises(ValueError):
        confusion_matrix([0, 6], [0, 0], num_classes=6)
