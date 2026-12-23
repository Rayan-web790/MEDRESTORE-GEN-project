"""
MedRestore Gen - Phase 4.11.2 patient-level segmentation metrics.

The endpoint is macro Dice on four HU-threshold-derived compartment pseudo-labels.
These labels are deterministic functions of the full-dose reference, not human
annotations and not clinically validated anatomical masks.

Absent-class rule used by the patient-level helper:
  * a class with zero reference and zero predicted pixels has Dice=None and is
    excluded from macro Dice;
  * macro Dice is the mean over present classes only;
  * the absent classes are reported explicitly.

Pooled cohort metrics are computed from a summed confusion matrix and reported
separately. Slice-level Dice is never averaged by this module.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

NUM_CLASSES = 4
CLASS_NAMES = ("air", "low_atten", "soft_tissue", "bone")


def confusion_matrix(pred: np.ndarray,
                     target: np.ndarray,
                     num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Rows = reference class, columns = predicted class."""
    p = np.asarray(pred)
    t = np.asarray(target)
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    if p.ndim != 2:
        raise ValueError("pred/target must be 2D; got %s" % (p.shape,))
    pi = p.astype(np.int64, copy=False).ravel()
    ti = t.astype(np.int64, copy=False).ravel()
    if pi.size == 0:
        raise ValueError("empty arrays")
    if pi.min() < 0 or pi.max() >= num_classes:
        raise ValueError("predicted class outside [0,%d)" % num_classes)
    if ti.min() < 0 or ti.max() >= num_classes:
        raise ValueError("reference class outside [0,%d)" % num_classes)
    flat = np.bincount(ti * num_classes + pi, minlength=num_classes * num_classes)
    return flat.reshape(num_classes, num_classes).astype(np.float64)


def metrics_from_patient_confusion(cm: np.ndarray,
                                   num_classes: int = NUM_CLASSES) -> dict:
    """Per-class Dice/IoU and patient macro Dice from ONE patient's confusion."""
    cm = np.asarray(cm, dtype=np.float64)
    if cm.shape != (num_classes, num_classes):
        raise ValueError("confusion matrix must be %dx%d" % (num_classes, num_classes))
    total = float(cm.sum())
    if total <= 0:
        raise ValueError("empty confusion matrix")

    inter = np.diag(cm).copy()
    row = cm.sum(axis=1)
    col = cm.sum(axis=0)
    denom = row + col
    union = denom - inter

    dice = [None] * num_classes
    iou = [None] * num_classes
    present = []
    absent = []
    for c in range(num_classes):
        if denom[c] > 0:
            present.append(c)
            dice[c] = float(2.0 * inter[c] / denom[c])
            iou[c] = float(inter[c] / union[c]) if union[c] > 0 else 1.0
        else:
            absent.append(c)

    macro = float(np.mean([dice[c] for c in present])) if present else None
    out = {
        "n_pixels": int(total),
        "pixel_accuracy": float(inter.sum() / total),
        "macro_dice": macro,
        "n_present_classes": len(present),
        "absent_classes": tuple(CLASS_NAMES[c] for c in absent),
        "pooled_definition": "confusion matrix for one patient",
    }
    for c, name in enumerate(CLASS_NAMES):
        out["dice_%d_%s" % (c, name)] = dice[c]
        out["iou_%d_%s" % (c, name)] = iou[c]
    return out


def pooled_metrics(confusions: Iterable[np.ndarray],
                   num_classes: int = NUM_CLASSES) -> dict:
    """Pooled cohort metrics from a SUM of per-patient confusion matrices."""
    total_cm = np.zeros((num_classes, num_classes), dtype=np.float64)
    n = 0
    for cm in confusions:
        cm = np.asarray(cm, dtype=np.float64)
        if cm.shape != (num_classes, num_classes):
            raise ValueError("confusion matrix must be %dx%d" % (num_classes, num_classes))
        total_cm += cm
        n += 1
    if n == 0:
        raise ValueError("no confusion matrices supplied")
    out = metrics_from_patient_confusion(total_cm, num_classes)
    out["pooled_definition"] = "single confusion matrix summed over all patients and slices"
    out["n_patients"] = n
    return out


def patient_balanced_summary(per_patient: Sequence[dict],
                             metric: str = "macro_dice") -> dict:
    """Equal-weight mean across patients (not across slices).

    Patients with metric=None are excluded and counted; no imputation.
    """
    vals = []
    missing = 0
    for row in per_patient:
        v = row.get(metric)
        if v is None:
            missing += 1
        else:
            vals.append(float(v))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "metric": metric,
        "patient_balanced_mean": float(arr.mean()) if arr.size else None,
        "patient_sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n_patients_used": int(arr.size),
        "n_patients_missing": int(missing),
        "patient_values": vals,
        "definition": "equal-weight mean of per-patient metrics; slices are not resampled",
    }


def condition_summary_across_seeds(seed_summaries: Sequence[dict]) -> dict:
    """Mean and sample SD of a condition's patient-balanced means across seeds."""
    vals = [s["patient_balanced_mean"] for s in seed_summaries
            if s.get("patient_balanced_mean") is not None]
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n_seeds": int(arr.size),
        "condition_mean": float(arr.mean()) if arr.size else None,
        "seed_sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "seed_values": vals,
    }
