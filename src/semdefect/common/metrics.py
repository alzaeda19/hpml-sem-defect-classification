"""Classification metrics shared by every workstream.

All functions take plain integer arrays (numpy or lists) so they can be used on
CPU without torch. Labels are 0-indexed class ids (Carinthia labels 1..6 are
mapped to 0..5 by the data module).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Four well-populated Carinthia classes (labels 1, 3, 4, 6 -> indices 0, 2, 3, 5). Classes 2 and 5 hold
# 8 and 4 images, so the accuracy target is judged on the four-class macro-F1 (docs/PLAN.md, decided).
FOUR_CLASS_IDX = (0, 2, 3, 5)


@dataclass
class ClassificationReport:
    num_classes: int
    confusion: np.ndarray  # [num_classes, num_classes], rows = true, cols = pred
    per_class_precision: np.ndarray
    per_class_recall: np.ndarray
    per_class_f1: np.ndarray
    support: np.ndarray
    accuracy: float
    macro_f1: float
    weighted_f1: float
    macro_f1_4: float = float("nan")
    class_names: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        names = self.class_names or [str(i) for i in range(self.num_classes)]
        return {
            "accuracy": float(self.accuracy),
            "macro_f1": float(self.macro_f1),
            "macro_f1_4": float(self.macro_f1_4),
            "weighted_f1": float(self.weighted_f1),
            "per_class": {
                n: {
                    "precision": float(self.per_class_precision[i]),
                    "recall": float(self.per_class_recall[i]),
                    "f1": float(self.per_class_f1[i]),
                    "support": int(self.support[i]),
                }
                for i, n in enumerate(names)
            },
            "confusion": self.confusion.tolist(),
        }


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch {y_true.shape} vs {y_pred.shape}")
    if y_true.size and (y_true.min() < 0 or y_true.max() >= num_classes):
        raise ValueError("y_true contains labels outside [0, num_classes)")
    if y_pred.size and (y_pred.min() < 0 or y_pred.max() >= num_classes):
        raise ValueError("y_pred contains labels outside [0, num_classes)")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def classification_report(y_true, y_pred, num_classes: int, class_names: list[str] | None = None) -> ClassificationReport:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(np.float64)
    pred_pos = cm.sum(axis=0).astype(np.float64)
    true_pos = cm.sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_pos > 0, tp / pred_pos, 0.0)
        recall = np.where(true_pos > 0, tp / true_pos, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    support = true_pos.astype(np.int64)
    total = int(cm.sum())
    accuracy = float(tp.sum() / total) if total else 0.0
    # macro-F1 averages over classes that have support OR predictions, matching sklearn's default
    # (sklearn includes all labels in `labels`; classes with zero support and zero predictions get F1=0).
    macro_f1 = float(f1.mean()) if num_classes else 0.0
    weighted_f1 = float((f1 * support).sum() / support.sum()) if support.sum() else 0.0
    # Four-class macro-F1 over FOUR_CLASS_IDX, computed from the full six-class confusion matrix (a
    # prediction of class 2 or 5 still counts as an error for the four classes). NaN if num_classes != 6.
    macro_f1_4 = float(np.mean(f1[list(FOUR_CLASS_IDX)])) if num_classes == 6 else float("nan")
    return ClassificationReport(
        num_classes=num_classes,
        confusion=cm,
        per_class_precision=precision,
        per_class_recall=recall,
        per_class_f1=f1,
        support=support,
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        macro_f1_4=macro_f1_4,
        class_names=list(class_names or []),
    )


def macro_f1_drop(baseline_macro_f1: float, candidate_macro_f1: float) -> float:
    """Return the drop in macro-F1 in percentage points (positive = candidate is worse)."""
    return 100.0 * (baseline_macro_f1 - candidate_macro_f1)
