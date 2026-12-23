"""Synthetic tests for patient-level segmentation metrics and exact sign-flip."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.segmentation_metrics import (
    confusion_matrix,
    metrics_from_patient_confusion,
    patient_balanced_summary,
    pooled_metrics,
)
from scripts.phase4.evaluation.sign_flip import exact_paired_sign_flip


def test_perfect_prediction_all_dice_one():
    target = np.array([[0, 0, 3], [1, 1, 2], [2, 3, 3]])
    cm = confusion_matrix(target, target)
    m = metrics_from_patient_confusion(cm)
    assert m["macro_dice"] == pytest.approx(1.0)
    assert m["pixel_accuracy"] == pytest.approx(1.0)
    assert m["n_present_classes"] == 4


def test_absent_classes_are_excluded_and_reported():
    target = np.zeros((4, 4), dtype=np.int64)
    target[0, :] = 3
    cm = confusion_matrix(target, target)
    m = metrics_from_patient_confusion(cm)
    assert m["dice_1_low_atten"] is None
    assert m["dice_2_soft_tissue"] is None
    assert m["absent_classes"] == ("low_atten", "soft_tissue")
    assert m["macro_dice"] == pytest.approx(1.0)
    assert m["n_present_classes"] == 2


def test_unequal_class_counts_affect_pooled_not_patient_balance():
    # Patient A: mostly air, one bone error.
    ta = np.zeros((10, 10), dtype=np.int64)
    ta[0, 0] = 3
    pa = ta.copy()
    pa[0, 0] = 0
    # Patient B: mostly bone, one air error.
    tb = np.full((10, 10), 3, dtype=np.int64)
    tb[0, 0] = 0
    pb = tb.copy()
    pb[0, 0] = 3

    cms = [confusion_matrix(pa, ta), confusion_matrix(pb, tb)]
    per_patient = [metrics_from_patient_confusion(c) for c in cms]
    pooled = pooled_metrics(cms)
    balanced = patient_balanced_summary(per_patient)

    assert balanced["n_patients_used"] == 2
    assert balanced["patient_balanced_mean"] == pytest.approx(
        np.mean([m["macro_dice"] for m in per_patient]))
    # The pooled macro is weighted by the dominant class counts and is a
    # different estimand; it must be reported separately.
    assert pooled["macro_dice"] != pytest.approx(balanced["patient_balanced_mean"])


def test_confusion_matrix_rejects_out_of_range():
    with pytest.raises(ValueError):
        confusion_matrix(np.array([[4]]), np.array([[0]]))
    with pytest.raises(ValueError):
        confusion_matrix(np.zeros((2, 2)), np.ones((2, 3)))


def test_sign_flip_all_positive_minimum_p():
    r = exact_paired_sign_flip([1.0, 2.0, 3.0, 4.0, 5.0])
    assert r.p_value == pytest.approx(2.0 / 32.0)
    assert r.p_value == pytest.approx(r.min_attainable_p)
    assert r.n_positive == 5 and r.n_negative == 0 and r.n_zero == 0


def test_sign_flip_all_negative():
    r = exact_paired_sign_flip([-1.0, -2.0, -3.0, -4.0, -5.0])
    assert r.p_value == pytest.approx(2.0 / 32.0)
    assert r.n_negative == 5


def test_sign_flip_mixed_signs():
    r = exact_paired_sign_flip([1.0, -1.0, 2.0, -2.0, 0.0])
    assert r.observed_mean == pytest.approx(0.0)
    assert r.p_value == pytest.approx(1.0)  # every |T| >= 0
    assert r.n_zero == 1


def test_sign_flip_zero_difference_raises_minimum_p():
    r = exact_paired_sign_flip([1.0, 1.0, 1.0, 1.0, 0.0])
    assert r.n_zero == 1
    assert r.p_value == pytest.approx(4.0 / 32.0)
    assert r.min_attainable_p == pytest.approx(4.0 / 32.0)


def test_sign_flip_ties_in_absolute_statistic():
    r = exact_paired_sign_flip([1.0, 1.0, -1.0, -1.0, 0.0])
    assert r.p_value == pytest.approx(1.0)


def test_sign_flip_requires_exactly_five():
    with pytest.raises(ValueError):
        exact_paired_sign_flip([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        exact_paired_sign_flip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
