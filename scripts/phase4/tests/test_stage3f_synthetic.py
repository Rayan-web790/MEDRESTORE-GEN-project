"""Synthetic tests for Stage 3F evaluation infrastructure.

No real patient images, checkpoints, or held-out test data are used.
"""

import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

from scripts.phase4.stage3f.stage3f_shared_evaluator import (
    HU_MIN, HU_MAX, DATA_RANGE, BODY_MASK_THRESHOLD,
    norm_to_hu, hu_to_norm, make_hu_converter, body_mask, valid_pixel_mask,
    compute_l1, compute_psnr, compute_ssim, compute_ssim_bgfilled,
    reconstruct_from_patches, sliding_window_positions, evaluate_full_image,
    verify_identical_support, verify_no_role_overlap, verify_manifest_completeness,
    verify_dose_condition, verify_checkpoint_hash, ARM_NAMES,
)
from scripts.phase4.stage3f.stage3f_patient_aggregation import (
    validate_slice_frame, aggregate_per_patient, aggregate_cohort,
    check_identical_inputs_across_arms, check_patient_role_leakage,
    check_no_missing_patients,
)
from scripts.phase4.stage3f.stage3f_checkpoint_selector import (
    CheckpointRecord, CheckpointSelectionError, verify_checkpoint,
    select_checkpoint, select_by_lowest_val_l1, compare_selection_metrics,
)
from scripts.phase4.stage3f.stage3f_manifest_builder import build_manifest, verify_manifest


# ---------------- HU conversion ----------------

def test_hu_conversion_roundtrip():
    arr = np.linspace(-1.0, 1.0, 10)
    hu = norm_to_hu(arr)
    assert hu[0] == pytest.approx(HU_MIN)
    assert hu[-1] == pytest.approx(HU_MAX)
    back = hu_to_norm(hu)
    np.testing.assert_allclose(back, arr, atol=1e-9)


def test_make_hu_converter_default():
    conv = make_hu_converter()
    x = np.array([-1.0, 0.0, 1.0])
    out = conv(x)
    np.testing.assert_allclose(out, [HU_MIN, (HU_MIN + HU_MAX) / 2, HU_MAX])


def test_body_mask_threshold():
    hu = np.array([-950.0, -800.0, 0.0, 1000.0])
    m = body_mask(hu)
    assert m.tolist() == [False, True, True, True]


def test_valid_pixel_mask():
    hu = np.array([-1024.0, -500.0, np.nan, 100.0])
    m = valid_pixel_mask(hu)
    assert m.tolist() == [False, True, False, True]


# ---------------- dimensions / spatial support ----------------

def test_matching_dimensions_l1():
    a = np.zeros((8, 8))
    b = np.ones((8, 8)) * 0.5
    assert compute_l1(a, b) == pytest.approx(0.5)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_l1(np.zeros((4, 4)), np.zeros((5, 5)))


def test_verify_identical_support_ok():
    refs = [np.zeros((8, 8)), np.zeros((8, 8))]
    preds = [np.zeros((8, 8))]
    verify_identical_support(refs, preds)


def test_verify_identical_support_fail():
    with pytest.raises(ValueError):
        verify_identical_support([np.zeros((8, 8))], [np.zeros((4, 4))])


# ---------------- patch reconstruction ----------------

def test_reconstruct_from_patches_basic():
    img = np.arange(16, dtype=np.float32).reshape(4, 4)
    # single patch covering whole image
    patches = img.reshape(1, 4, 4)
    pos = [(0, 0)]
    out = reconstruct_from_patches(patches, pos, (4, 4), 4)
    np.testing.assert_allclose(out, img)


def test_reconstruct_overlapping_averages():
    # two identical overlapping patches
    p = np.ones((2, 2), dtype=np.float32)
    patches = np.stack([p, p], axis=0)
    pos = [(0, 0), (0, 1)]
    out = reconstruct_from_patches(patches, pos, (2, 3), 2)
    # first col count 1 ->1; middle col count 2 ->1; last col count1 ->1
    np.testing.assert_allclose(out, np.ones((2, 3)))


def test_sliding_window_covers_full():
    pos = sliding_window_positions(10, 10, 4, 3)
    ys = sorted(set(y for y, x in pos))
    xs = sorted(set(x for y, x in pos))
    assert ys[0] == 0 and ys[-1] == 6
    assert xs[0] == 0 and xs[-1] == 6
    # covers bottom-right corner
    assert (6, 6) in pos


def test_sliding_window_border_patch():
    pos = sliding_window_positions(5, 5, 3, 2)
    assert (2, 2) in pos  # last patch aligned to border


def test_sliding_window_invalid():
    with pytest.raises(ValueError):
        sliding_window_positions(4, 4, 5, 2)
    with pytest.raises(ValueError):
        sliding_window_positions(4, 4, 3, 0)


# ---------------- mask consistency ----------------

def test_mask_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_l1(np.zeros((4, 4)), np.zeros((4, 4)), mask=np.zeros((3, 3), dtype=bool))


def test_empty_mask_raises():
    with pytest.raises(ValueError):
        compute_l1(np.zeros((4, 4)), np.zeros((4, 4)), mask=np.zeros((4, 4), dtype=bool))


def test_psnr_empty_mask_raises():
    with pytest.raises(ValueError):
        compute_psnr(np.zeros((4, 4)), np.zeros((4, 4)), mask=np.zeros((4, 4), dtype=bool))


# ---------------- PSNR / SSIM ----------------

def test_psnr_perfect():
    a = np.random.rand(8, 8)
    assert compute_psnr(a, a) == float("inf")


def test_ssim_perfect():
    a = np.random.rand(8, 8)
    assert compute_ssim(a, a) == pytest.approx(1.0)


def test_ssim_shape_mismatch():
    with pytest.raises(ValueError):
        compute_ssim(np.zeros((4, 4)), np.zeros((5, 5)))


def test_ssim_bgfilled():
    ref = np.zeros((8, 8))
    pred = np.zeros((8, 8))
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    val = compute_ssim_bgfilled(pred, ref, mask)
    assert np.isfinite(val)


# ---------------- evaluate_full_image ----------------

def test_evaluate_full_image():
    ref = np.ones((8, 8))
    inp = np.zeros((8, 8))
    def fn(x):
        return ref.copy()
    res = evaluate_full_image(fn, ref, inp, mask=np.ones((8, 8), dtype=bool))
    assert res["l1"] == 0.0
    assert res["psnr"] == float("inf")
    assert "ssim" in res
    assert res["n_pixels"] == 64


def test_evaluate_full_image_shape_mismatch():
    ref = np.ones((4, 4))
    inp = np.zeros((4, 4))
    def fn(x):
        return np.zeros((3, 3))
    with pytest.raises(ValueError):
        evaluate_full_image(fn, ref, inp)


# ---------------- identical spatial support across arms ----------------

def test_identical_support_all_arms():
    # synthetic: all arms produce same shape
    shapes = [(512, 512)] * 4
    assert len(set(shapes)) == 1


def test_arm_names():
    assert ARM_NAMES == ["NLM", "P2", "P2+Sobel", "RED-CNN"]


# ---------------- aggregation ----------------

def _make_slice_df():
    rows = []
    for model in ["P2", "NLM"]:
        for pid in ["P1", "P2"]:
            for i in range(3):
                rows.append({
                    "model": model, "fold": 1, "patient_id": pid,
                    "dose_condition": "sim_dose_10pct", "slice_id": i,
                    "n_valid_pixels": 100, "l1": 0.1 + 0.01 * i,
                    "psnr": 30.0 + i, "ssim": 0.9 + 0.01 * i,
                })
    return pd.DataFrame(rows)


def test_aggregate_per_patient():
    df = _make_slice_df()
    out = aggregate_per_patient(df)
    assert len(out) == 4  # 2 models x 2 patients
    assert "slice_count" in out.columns
    assert (out["slice_count"] == 3).all()
    assert "mean_l1" in out.columns
    assert "mean_psnr" in out.columns
    p = out[(out["model"] == "P2") & (out["patient_id"] == "P1")].iloc[0]
    assert p["n_valid_pixels"] == 300


def test_aggregate_cohort():
    df = _make_slice_df()
    pdf = aggregate_per_patient(df)
    cdf = aggregate_cohort(pdf)
    assert "n_patients" in cdf.columns
    assert (cdf["n_patients"] == 2).all()


def test_validate_slice_frame_missing():
    with pytest.raises(ValueError):
        validate_slice_frame(pd.DataFrame({"a": [1]}))


def test_validate_slice_frame_bad_dose():
    df = _make_slice_df()
    df["dose_condition"] = "clinical_low_dose"
    with pytest.raises(ValueError):
        validate_slice_frame(df)


def test_check_identical_inputs_ok():
    df = _make_slice_df()
    f1 = df[df["model"] == "P2"].copy()
    f2 = df[df["model"] == "NLM"].copy()
    # align keys
    check_identical_inputs_across_arms([f1, f2])


def test_check_identical_inputs_fail():
    df = _make_slice_df()
    f1 = df[df["model"] == "P2"].copy()
    f2 = df[df["model"] == "NLM"].iloc[:-1].copy()
    with pytest.raises(ValueError):
        check_identical_inputs_across_arms([f1, f2])


def test_check_patient_role_leakage_ok():
    folds = {"1": {"train": ["A", "B"], "val": ["C"], "test": ["D"]}}
    check_patient_role_leakage(folds)


def test_check_patient_role_leakage_fail():
    folds = {"1": {"train": ["A"], "val": ["A"], "test": ["D"]}}
    with pytest.raises(ValueError):
        check_patient_role_leakage(folds)


def test_check_no_missing_patients_ok():
    mdf = pd.DataFrame({"patient_id": ["A", "B"]})
    folds = {"1": {"train": ["A"], "val": ["B"], "test": []}}
    check_no_missing_patients(mdf, folds)


def test_check_no_missing_patients_fail():
    mdf = pd.DataFrame({"patient_id": ["A"]})
    folds = {"1": {"train": ["A"], "val": ["B"], "test": []}}
    with pytest.raises(ValueError):
        check_no_missing_patients(mdf, folds)


# ---------------- integrity: role overlap ----------------

def test_verify_no_role_overlap_ok():
    verify_no_role_overlap({"P1": "train", "P2": "val"})


def test_verify_no_role_overlap_fail():
    with pytest.raises(ValueError):
        verify_no_role_overlap({"P1": ["train", "val"]})


def test_verify_manifest_completeness_ok():
    df = pd.DataFrame({"patient_id": ["A"] * 50})
    verify_manifest_completeness(df, ["A"], expected_slices_per_patient=50)


def test_verify_manifest_completeness_missing():
    df = pd.DataFrame({"patient_id": ["A"] * 50})
    with pytest.raises(ValueError):
        verify_manifest_completeness(df, ["A", "B"], expected_slices_per_patient=50)


def test_verify_dose_condition():
    verify_dose_condition("sim_dose_10pct")
    with pytest.raises(ValueError):
        verify_dose_condition("clinical_low_dose")


# ---------------- checkpoint selection ----------------

def _records():
    return [
        CheckpointRecord(model="P2", checkpoint_id="a", microbatch=5000, opt_step=625, val_l1=0.05),
        CheckpointRecord(model="P2", checkpoint_id="b", microbatch=10000, opt_step=1250, val_l1=0.04),
        CheckpointRecord(model="P2", checkpoint_id="c", microbatch=15000, opt_step=1875, val_l1=0.04),
    ]


def test_select_by_lowest_val_l1_tie_earliest():
    recs = _records()
    sel = select_by_lowest_val_l1(recs)
    assert sel.checkpoint_id == "b"  # tie 0.04 -> earliest opt_step 1250


def test_select_checkpoint_test_metric_forbidden():
    recs = [CheckpointRecord(model="P2", checkpoint_id="x", val_l1=0.03, uses_test_metric=True)]
    with pytest.raises(CheckpointSelectionError):
        select_by_lowest_val_l1(recs)


def test_select_checkpoint_missing_metric():
    recs = [CheckpointRecord(model="P2", checkpoint_id="x")]
    with pytest.raises(CheckpointSelectionError):
        select_by_lowest_val_l1(recs)


def test_compare_selection_metrics():
    recs = _records()
    out = compare_selection_metrics(recs)
    assert out["selected"] == "b"
    assert out["n_candidates"] == 3


# ---------------- checkpoint hash / corruption ----------------

def test_verify_checkpoint_hash_ok():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(b"hello")
        path = f.name
    try:
        h = hashlib.sha256(b"hello").hexdigest()
        verify_checkpoint_hash(path, h)
    finally:
        os.remove(path)


def test_verify_checkpoint_hash_fail():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(b"hello")
        path = f.name
    try:
        with pytest.raises(ValueError):
            verify_checkpoint_hash(path, "0" * 64)
    finally:
        os.remove(path)


def test_verify_checkpoint_missing_file():
    rec = CheckpointRecord(model="P2", checkpoint_id="x", path="/no/such/file.pt",
                           expected_sha256="0" * 64)
    with pytest.raises(CheckpointSelectionError):
        verify_checkpoint(rec)


def test_verify_checkpoint_corrupt_empty():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        path = f.name
    try:
        rec = CheckpointRecord(model="P2", checkpoint_id="x", path=path,
                               expected_sha256=hashlib.sha256(b"").hexdigest())
        # empty file hash matches empty, but size 0 -> corrupt
        with pytest.raises(CheckpointSelectionError):
            verify_checkpoint(rec)
    finally:
        os.remove(path)


# ---------------- manifest builder ----------------

def test_build_and_verify_manifest():
    out = os.path.join(tempfile.gettempdir(), "stage3f_test_manifest.csv")
    try:
        df = build_manifest(out)
        assert len(df) == 49 * 50
        assert df["patient_id"].nunique() == 49
        assert set(df.groupby("patient_id").size().unique()) == {50}
        verify_manifest(out)
    finally:
        if os.path.exists(out):
            os.remove(out)


def test_manifest_role_no_overlap():
    out = os.path.join(tempfile.gettempdir(), "stage3f_test_manifest2.csv")
    try:
        df = build_manifest(out)
        # one role per patient
        for pid, g in df.groupby("patient_id"):
            assert g["fold_role"].nunique() == 1
    finally:
        if os.path.exists(out):
            os.remove(out)