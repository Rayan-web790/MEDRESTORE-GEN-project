"""Additional synthetic tests for Stage 3F.1 audit."""

import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from scripts.phase4.stage3f.stage3f_shared_evaluator import (
    reconstruct_from_patches, sliding_window_positions, compute_l1,
)
from scripts.phase4.stage3f.stage3f_patient_aggregation import (
    aggregate_per_patient, aggregate_cohort, validate_slice_frame,
)


def test_reconstruct_constant_image():
    img = np.full((8, 8), 3.0, dtype=np.float32)
    patches = img.reshape(1, 8, 8)
    out = reconstruct_from_patches(patches, [(0, 0)], (8, 8), 8)
    np.testing.assert_allclose(out, img)


def test_reconstruct_gradient():
    img = np.arange(64, dtype=np.float32).reshape(8, 8)
    patches = img.reshape(1, 8, 8)
    out = reconstruct_from_patches(patches, [(0, 0)], (8, 8), 8)
    np.testing.assert_allclose(out, img)


def test_reconstruct_edges_and_borders():
    img = np.zeros((8, 8), dtype=np.float32)
    img[0, :] = 1.0
    img[:, 0] = 1.0
    img[-1, :] = 2.0
    patches = img.reshape(1, 8, 8)
    out = reconstruct_from_patches(patches, [(0, 0)], (8, 8), 8)
    np.testing.assert_allclose(out, img)


def test_reconstruct_overlapping_patches_exact():
    # two halves that overlap; averaging yields original where both present
    img = np.ones((4, 4), dtype=np.float32) * 5.0
    p = img.copy()
    patches = np.stack([p, p], axis=0)
    pos = [(0, 0), (0, 0)]
    out = reconstruct_from_patches(patches, pos, (4, 4), 4)
    np.testing.assert_allclose(out, img)


def test_sliding_window_border_alignment():
    pos = sliding_window_positions(8, 8, 3, 3)
    # last patch top-left must be 5 (8-3)
    assert (5, 5) in pos


def test_aggregation_unequal_slice_counts():
    rows = []
    # patient A: 5 slices, patient B: 2 slices
    for i in range(5):
        rows.append({"model": "P2", "fold": 1, "patient_id": "A",
                     "dose_condition": "sim_dose_10pct", "slice_id": i,
                     "n_valid_pixels": 100, "l1": 0.1})
    for i in range(2):
        rows.append({"model": "P2", "fold": 1, "patient_id": "B",
                     "dose_condition": "sim_dose_10pct", "slice_id": i,
                     "n_valid_pixels": 100, "l1": 0.2})
    df = pd.DataFrame(rows)
    pdf = aggregate_per_patient(df)
    # each patient contributes one mean, equal weight in cohort
    assert len(pdf) == 2
    cdf = aggregate_cohort(pdf)
    # cohort mean should be (0.1+0.2)/2 = 0.15, not weighted by slice count
    assert cdf["mean_l1_mean"].iloc[0] == pytest.approx(0.15)


def test_aggregation_unequal_valid_pixels():
    rows = []
    for i in range(3):
        rows.append({"model": "P2", "fold": 1, "patient_id": "A",
                     "dose_condition": "sim_dose_10pct", "slice_id": i,
                     "n_valid_pixels": 50, "l1": 0.1})
    for i in range(3):
        rows.append({"model": "P2", "fold": 1, "patient_id": "B",
                     "dose_condition": "sim_dose_10pct", "slice_id": i,
                     "n_valid_pixels": 200, "l1": 0.2})
    df = pd.DataFrame(rows)
    pdf = aggregate_per_patient(df)
    # n_valid_pixels summed per patient
    a = pdf[pdf.patient_id == "A"].iloc[0]
    b = pdf[pdf.patient_id == "B"].iloc[0]
    assert a["n_valid_pixels"] == 150
    assert b["n_valid_pixels"] == 600
    # mean_l1 still unweighted by pixel count
    assert a["mean_l1"] == pytest.approx(0.1)
    assert b["mean_l1"] == pytest.approx(0.2)


def test_missing_patient_detected():
    from scripts.phase4.stage3f.stage3f_patient_aggregation import check_no_missing_patients
    mdf = pd.DataFrame({"patient_id": ["A"]})
    folds = {"1": {"train": ["A"], "val": ["B"], "test": []}}
    with pytest.raises(ValueError):
        check_no_missing_patients(mdf, folds)


def test_l1_identical_definition():
    # L1 on full image vs masked must be consistent
    a = np.zeros((4, 4))
    b = np.ones((4, 4)) * 0.5
    full = compute_l1(a, b)
    mask = np.ones((4, 4), dtype=bool)
    masked = compute_l1(a, b, mask)
    assert full == pytest.approx(masked)