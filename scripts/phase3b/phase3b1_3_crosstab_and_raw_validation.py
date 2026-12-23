#!/usr/bin/env python3
"""
Phase 3B.1.3 — Task 1 & Task 3: Residual State × Tissue Cross-Tabulation
and Raw DICOM HU Boundary Validation

Task 1: Cross-tabulate the four lower-boundary floor clipping states with
        the four HU-defined tissue compartments, reporting voxel counts,
        percentages, mean signed residuals and total HU·voxel contributions.

Task 3: Validate that raw DICOM HU reconstruction is feasible and check
        boundary classifications against original pre-clipping HU values
        from a representative sample of patients.

STRICT RESTRICTIONS:
- No model training.
- No Phase 4.
- No modification of raw DICOMs, tensors, manifests, or Phase 3A artifacts.
- Write outputs to: reports/phase_3b_1_3/
"""

import os
import gc
import csv
import glob
import json
import numpy as np
import pandas as pd
import torch
import pydicom

REPORT_DIR = "reports/phase_3b_1_3"
DATA_ROOT = "datasets/processed/phase3b"
RAW_ROOT = "datasets/raw"
MANIFEST_ROOT = "datasets/manifests"
os.makedirs(REPORT_DIR, exist_ok=True)

NORM_SCALE = 1250.0
HU_MIN = -1000.0
HU_MAX = 1500.0

def hu_from_norm(norm_arr):
    """Reconstruct clipped HU from normalized tensor values (float64)."""
    return (norm_arr.astype(np.float64) + 1.0) * NORM_SCALE + HU_MIN

# ============================================================
# TASK 1: 4-STATE × 4-TISSUE CROSS-TABULATION
# ============================================================
print("=" * 70)
print("TASK 1: Residual State × Tissue Compartment Cross-Tabulation")
print("=" * 70)

patient_split_df = pd.read_csv(os.path.join(MANIFEST_ROOT, "patient_split.csv"))

# Accumulators: [state][tissue] -> {count, sum_res, sum_sq_res}
states = ["both_floor", "full_floor_only", "low_floor_only", "neither_floor"]
tissues = ["air", "lung", "soft", "bone"]

cross = {s: {t: {"count": 0, "sum_res": 0.0, "sum_sq_res": 0.0} for t in tissues} for s in states}
grand_total_voxels = 0

for _, pt_row in patient_split_df.iterrows():
    pid = pt_row["patient_id"]
    split = pt_row["split"]
    shard_file = os.path.join(DATA_ROOT, split, f"{pid}.pt")

    shard = torch.load(shard_file, weights_only=False, map_location="cpu")
    f_norm = shard["full_dose_normalized"].numpy().squeeze(1).astype(np.float64)  # [N,512,512]
    l_norm = shard["low_dose_normalized"].numpy().squeeze(1).astype(np.float64)
    del shard; gc.collect()

    f_hu = hu_from_norm(f_norm)
    l_hu = hu_from_norm(l_norm)
    res_hu = f_hu - l_hu

    # State masks (using normalized boundary: == -1.0)
    m_f_fl = (f_norm <= -1.0)
    m_l_fl = (l_norm <= -1.0)
    state_masks = {
        "both_floor":     m_f_fl & m_l_fl,
        "full_floor_only": m_f_fl & ~m_l_fl,
        "low_floor_only":  ~m_f_fl & m_l_fl,
        "neither_floor":   ~m_f_fl & ~m_l_fl,
    }

    # Tissue masks (defined on reconstructed full-dose clipped HU)
    tissue_masks = {
        "air":  f_hu < -700.0,
        "lung": (f_hu >= -700.0) & (f_hu < -200.0),
        "soft": (f_hu >= -200.0) & (f_hu <= 200.0),
        "bone": f_hu > 200.0,
    }

    grand_total_voxels += f_norm.size

    for s_name, s_mask in state_masks.items():
        for t_name, t_mask in tissue_masks.items():
            cell_mask = s_mask & t_mask
            cnt = int(np.sum(cell_mask))
            if cnt > 0:
                r_vals = res_hu[cell_mask]
                cross[s_name][t_name]["count"] += cnt
                cross[s_name][t_name]["sum_res"] += float(np.sum(r_vals))
                cross[s_name][t_name]["sum_sq_res"] += float(np.sum(r_vals ** 2))

    del f_norm, l_norm, f_hu, l_hu, res_hu, m_f_fl, m_l_fl
    del state_masks, tissue_masks
    gc.collect()

print(f"Total voxels processed: {grand_total_voxels:,}")

# Build output table
state_labels = {
    "both_floor":     "Both at lower boundary (f=-1.0 & l=-1.0)",
    "full_floor_only": "Full-dose at lower boundary only (f=-1.0 & l>-1.0)",
    "low_floor_only":  "Low-dose at lower boundary only (f>-1.0 & l=-1.0)",
    "neither_floor":   "Neither at lower boundary (f>-1.0 & l>-1.0)",
}
tissue_labels = {
    "air":  "Air (<-700 HU in full-dose)",
    "lung": "Lung ([-700,-200) HU in full-dose)",
    "soft": "Soft Tissue ([-200,200] HU in full-dose)",
    "bone": "Bone (>200 HU in full-dose)",
}

rows = []
for s_name in states:
    for t_name in tissues:
        c = cross[s_name][t_name]
        cnt = c["count"]
        s_res = c["sum_res"]
        mean_res = s_res / cnt if cnt > 0 else 0.0
        rows.append({
            "clipping_state": state_labels[s_name],
            "tissue_compartment": tissue_labels[t_name],
            "voxel_count": cnt,
            "pct_of_total_cohort": 100.0 * cnt / grand_total_voxels,
            "mean_residual_hu": mean_res,
            "total_residual_hu_voxels": s_res,
        })

crosstab_df = pd.DataFrame(rows)
out_csv = os.path.join(REPORT_DIR, "residual_state_tissue_crosstab.csv")
crosstab_df.to_csv(out_csv, index=False)
print(f"\nSaved cross-tabulation: {out_csv}")

# Print summary
print("\nKey State 4 (Neither at floor) × Tissue decomposition:")
s4_rows = crosstab_df[crosstab_df["clipping_state"].str.startswith("Neither")]
print(s4_rows[["tissue_compartment", "voxel_count", "pct_of_total_cohort", "mean_residual_hu", "total_residual_hu_voxels"]].to_string(index=False))

# ============================================================
# TASK 3: RAW DICOM HU BOUNDARY VALIDATION (read-only sample)
# ============================================================
print("\n" + "=" * 70)
print("TASK 3: Raw DICOM HU Reconstruction & Boundary Validation (Sample)")
print("=" * 70)

# Sample: 1 patient per split, 5 slices each
sample_patients = {
    "train": "<LOCAL_PATIENT_ID>",
    "val":   "<LOCAL_PATIENT_ID>",
    "test":  "<LOCAL_PATIENT_ID>",
}

pairs_manifest = pd.read_csv(os.path.join(DATA_ROOT, "full_cohort_pairs_manifest.csv"))

validation_rows = []
raw_dicom_feasible = True

for split_name, pid in sample_patients.items():
    pt_pairs = pairs_manifest[pairs_manifest["patient_id"] == pid].head(5)
    shard_file = os.path.join(DATA_ROOT, split_name, f"{pid}.pt")
    shard = torch.load(shard_file, weights_only=False, map_location="cpu")
    f_norm_shard = shard["full_dose_normalized"].numpy().squeeze(1)
    l_norm_shard = shard["low_dose_normalized"].numpy().squeeze(1)
    meta = shard["slices_metadata"]
    del shard; gc.collect()

    for slice_idx, (_, row) in enumerate(pt_pairs.iterrows()):
        f_path = row["full_relative_path"]
        l_path = row["low_relative_path"]

        try:
            f_ds = pydicom.dcmread(f_path, stop_before_pixels=False)
            l_ds = pydicom.dcmread(l_path, stop_before_pixels=False)

            f_raw = f_ds.pixel_array.astype(np.float32)
            l_raw = l_ds.pixel_array.astype(np.float32)
            f_hu_orig = f_raw * float(f_ds.RescaleSlope) + float(f_ds.RescaleIntercept)
            l_hu_orig = l_raw * float(l_ds.RescaleSlope) + float(l_ds.RescaleIntercept)

            # Tensor-reconstructed values
            f_norm_sl = f_norm_shard[slice_idx].astype(np.float64)
            l_norm_sl = l_norm_shard[slice_idx].astype(np.float64)
            f_hu_tensor = (f_norm_sl + 1.0) * NORM_SCALE + HU_MIN
            l_hu_tensor = (l_norm_sl + 1.0) * NORM_SCALE + HU_MIN

            # Compare tensor-boundary flags with raw HU
            # Full-dose
            n_f_at_boundary = int(np.sum(f_norm_shard[slice_idx] <= -1.0))
            n_f_strictly_below_1000 = int(np.sum(f_hu_orig < HU_MIN))
            n_f_exactly_at_1000 = int(np.sum(f_hu_orig == HU_MIN))
            # Low-dose
            n_l_at_boundary = int(np.sum(l_norm_shard[slice_idx] <= -1.0))
            n_l_strictly_below_1000 = int(np.sum(l_hu_orig < HU_MIN))
            n_l_exactly_at_1000 = int(np.sum(l_hu_orig == HU_MIN))

            # Tensor says at boundary = either raw HU <= -1000 (clipped) or was == -1000
            n_explained_full = n_f_strictly_below_1000 + n_f_exactly_at_1000
            n_explained_low = n_l_strictly_below_1000 + n_l_exactly_at_1000
            
            validation_rows.append({
                "patient_id": pid,
                "split": split_name,
                "slice_idx": slice_idx,
                "full_path": f_path,
                "total_voxels": 512 * 512,
                "f_at_lower_boundary_tensor": n_f_at_boundary,
                "f_strictly_below_1000_raw": n_f_strictly_below_1000,
                "f_exactly_at_1000_raw": n_f_exactly_at_1000,
                "f_explained_total": n_explained_full,
                "f_unexplained": n_f_at_boundary - n_explained_full,
                "l_at_lower_boundary_tensor": n_l_at_boundary,
                "l_strictly_below_1000_raw": n_l_strictly_below_1000,
                "l_exactly_at_1000_raw": n_l_exactly_at_1000,
                "l_explained_total": n_explained_low,
                "l_unexplained": n_l_at_boundary - n_explained_low,
            })

        except Exception as e:
            print(f"  Warning: Could not read raw DICOM for {pid} slice {slice_idx}: {e}")
            raw_dicom_feasible = False
            validation_rows.append({
                "patient_id": pid, "split": split_name, "slice_idx": slice_idx,
                "full_path": f_path, "total_voxels": 512 * 512,
                "f_at_lower_boundary_tensor": "ERROR", "note": str(e)
            })

val_df = pd.DataFrame(validation_rows)
val_csv = os.path.join(REPORT_DIR, "raw_hu_boundary_validation.csv")
val_df.to_csv(val_csv, index=False)

print("\nRaw DICOM HU Boundary Validation Sample (15 slices across 3 patients):")
display_cols = ["patient_id", "slice_idx",
                "f_at_lower_boundary_tensor", "f_strictly_below_1000_raw", "f_exactly_at_1000_raw", "f_unexplained",
                "l_at_lower_boundary_tensor", "l_strictly_below_1000_raw", "l_exactly_at_1000_raw", "l_unexplained"]
print(val_df[display_cols].to_string(index=False))
print(f"\nSaved validation results: {val_csv}")

print("\n" + "=" * 70)
print("Phase 3B.1.3 Tasks 1 & 3 complete.")
print("=" * 70)

