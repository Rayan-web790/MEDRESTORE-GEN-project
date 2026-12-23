#!/usr/bin/env python3
"""
Phase 4.1 — Pre-Execution Verification Script
Verifies all prerequisites, manifests, paths, and configurations before dataset generation.
"""

import os
import sys
import yaml
import pandas as pd
import pydicom

print("=" * 80)
print("PHASE 4.1: PRE-EXECUTION VERIFICATION")
print("=" * 80)

# 1. Read configs
config_path = "configs/phase4/experiment_plan.yaml"
assert os.path.exists(config_path), f"Missing config: {config_path}"
with open(config_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
print(f"[PASS] Successfully read {config_path}")

# 2. Read subset sampling manifest
manifest_path = "reports/phase4_dose_simulation/subset_sampling_manifest.csv"
assert os.path.exists(manifest_path), f"Missing manifest: {manifest_path}"
sub_df = pd.read_csv(manifest_path)
assert len(sub_df) == 490, f"Expected 490 rows in subset manifest, found {len(sub_df)}"
print(f"[PASS] Successfully read {manifest_path} (490 rows)")

# 3. Read frozen patient split manifest
frozen_split_path = "datasets/manifests/patient_split.csv"
assert os.path.exists(frozen_split_path), f"Missing frozen patient split: {frozen_split_path}"
split_df = pd.read_csv(frozen_split_path)
assert len(split_df) == 49, f"Expected 49 patients in patient_split.csv, found {len(split_df)}"
print(f"[PASS] Successfully read {frozen_split_path} (49 patients)")

# 4. Verify patient split separation and counts
train_pts = set(split_df[split_df["split"] == "train"]["patient_id"])
val_pts = set(split_df[split_df["split"] == "val"]["patient_id"])
test_pts = set(split_df[split_df["split"] == "test"]["patient_id"])

assert len(train_pts) == 39, f"Expected 39 train patients, got {len(train_pts)}"
assert len(val_pts) == 5, f"Expected 5 val patients, got {len(val_pts)}"
assert len(test_pts) == 5, f"Expected 5 test patients, got {len(test_pts)}"

# Check disjointness
assert len(train_pts & val_pts) == 0, f"Leakage Train/Val: {train_pts & val_pts}"
assert len(train_pts & test_pts) == 0, f"Leakage Train/Test: {train_pts & test_pts}"
assert len(val_pts & test_pts) == 0, f"Leakage Val/Test: {val_pts & test_pts}"
print(f"[PASS] Zero patient-level leakage confirmed across all splits")

# 5. Check subset manifest patient distribution
sub_train_pts = set(sub_df[sub_df["split"] == "train"]["patient_id"])
sub_val_pts = set(sub_df[sub_df["split"] == "val"]["patient_id"])
sub_test_pts = set(sub_df[sub_df["split"] == "test"]["patient_id"])

assert sub_train_pts == train_pts, "Mismatch between subset train patients and frozen split"
assert sub_val_pts == val_pts, "Mismatch between subset val patients and frozen split"
assert sub_test_pts == test_pts, "Mismatch between subset test patients and frozen split"

# Check exactly 10 slices per patient
pt_counts = sub_df["patient_id"].value_counts()
assert (pt_counts == 10).all(), f"Not all patients have 10 slices: {pt_counts[pt_counts != 10]}"
print(f"[PASS] Subset manifest matches frozen split exactly: 39 train pts (390 slices), 5 val pts (50 slices), 5 test pts (50 slices)")

# 6. Verify existence and readability of all 490 source DICOM pairs
print("Verifying all 490 reference DICOM slice pairs on disk...")
missing_full = 0
missing_low = 0
for idx, r in sub_df.iterrows():
    f_path = r["full_relative_path"]
    l_path = r["low_relative_path"]
    if not os.path.exists(f_path):
        print(f"  [ERROR] Missing full-dose DICOM: {f_path}")
        missing_full += 1
    if not os.path.exists(l_path):
        print(f"  [ERROR] Missing native low-dose DICOM: {l_path}")
        missing_low += 1

assert missing_full == 0, f"Missing {missing_full} full-dose files"
assert missing_low == 0, f"Missing {missing_low} low-dose files"
print(f"[PASS] All 490 full-dose and 490 native low-dose DICOM files verified on disk")

# 7. Spot check DICOM headers and geometry
sample_row = sub_df.iloc[0]
ds_full = pydicom.dcmread(sample_row["full_relative_path"], stop_before_pixels=True)
ds_low = pydicom.dcmread(sample_row["low_relative_path"], stop_before_pixels=True)
assert ds_full.Modality == "CT", "Modality is not CT"
assert float(ds_full.PixelSpacing[0]) > 0, "Invalid pixel spacing"
print(f"[PASS] Sample DICOM header verified (Modality: {ds_full.Modality}, Spacing: {ds_full.PixelSpacing})")

# 8. Check simulation config and seed assignments
dose_cfg = cfg["dataset"]["dose_conditions"]
assert "dose_25pct" in dose_cfg and dose_cfg["dose_25pct"]["I0"] == 25000.0, "Invalid 25% dose config"
assert "dose_10pct" in dose_cfg and dose_cfg["dose_10pct"]["I0"] == 10000.0, "Invalid 10% dose config"
assert "seed_25pct" in sub_df.columns and "seed_10pct" in sub_df.columns, "Missing seed columns"
assert not sub_df["seed_25pct"].isnull().any(), "Null seeds found"
assert not sub_df["seed_10pct"].isnull().any(), "Null seeds found"
print(f"[PASS] Simulation physics, dose settings (I0=25k, 10k), and deterministic seeds verified")

print("=" * 80)
print("ALL PRE-EXECUTION VERIFICATION CHECKS PASSED (100% GO)")
print("=" * 80)
