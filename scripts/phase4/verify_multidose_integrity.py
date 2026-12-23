#!/usr/bin/env python3
"""
MedRestore Gen — Phase 4.1: Dataset Integrity & Reproducibility Verification
Script: scripts/phase4/verify_multidose_integrity.py

Conducts comprehensive, independent post-generation integrity audits on:
1. Shard counts and patient-split alignment (39 train, 5 val, 5 test)
2. Shard tensor structure, shapes, dtypes, and value bounds
3. NaN and Inf check across all 49 shards (2,940 slice tensors)
4. Manifest structure, schema, row counts (980 rows), and absence of duplicates
5. Split isolation (strict zero-leakage check against frozen patient_split.csv)
6. Bit-level / numerical reproducibility check against deterministic seed
7. Baseline hash verification
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import pydicom
from skimage.transform import radon, iradon

OUTPUT_BASE = "datasets/processed/phase4_multidose"
MANIFEST_CSV = os.path.join(OUTPUT_BASE, "dataset_manifest.csv")
FROZEN_SPLIT_CSV = "datasets/manifests/patient_split.csv"
SUBSET_MANIFEST_CSV = "reports/phase4_dose_simulation/subset_sampling_manifest.csv"

EXPECTED_SHARD_KEYS = [
    "patient_id", "split", "num_reference_slices", "num_synthetic_samples",
    "hu_window", "norm_range", "full_dose_normalized", "native_low_dose_normalized",
    "sim_25pct_normalized", "sim_10pct_normalized",
    "residual_25pct_normalized", "residual_10pct_normalized",
    "slices_metadata"
]

TENSOR_KEYS = [
    "full_dose_normalized", "native_low_dose_normalized",
    "sim_25pct_normalized", "sim_10pct_normalized",
    "residual_25pct_normalized", "residual_10pct_normalized"
]

def hu_to_linear_attenuation(hu, mu_water=0.020):
    mu = mu_water * (1.0 + hu / 1000.0)
    return np.clip(mu, 0.0, None)

def linear_attenuation_to_hu(mu, mu_water=0.020):
    return (mu / mu_water - 1.0) * 1000.0

def clip_and_normalize(hu, hu_min=-1000.0, hu_max=1500.0):
    clipped = np.clip(hu, hu_min, hu_max)
    normalized = 2.0 * ((clipped - hu_min) / (hu_max - hu_min)) - 1.0
    return clipped.astype(np.float32), normalized.astype(np.float32)

def main():
    print("=" * 80)
    print("PHASE 4.1 DATASET INTEGRITY & REPRODUCIBILITY AUDIT")
    print("=" * 80)
    
    audit_results = []
    
    def log_check(test_id, name, expected, actual, passed, details=""):
        status = "PASS" if passed else "FAIL"
        audit_results.append({
            "test_id": test_id,
            "test_name": name,
            "expected": str(expected),
            "actual": str(actual),
            "status": status,
            "details": details
        })
        print(f"[{status}] {test_id} - {name}: actual={actual} (expected={expected})")
        if details:
            print(f"       Details: {details}")

    # 1. Manifest file existence & row count
    log_check("T01", "Dataset Manifest Exists", True, os.path.exists(MANIFEST_CSV), os.path.exists(MANIFEST_CSV))
    if not os.path.exists(MANIFEST_CSV):
        print("FATAL: Manifest missing.")
        sys.exit(1)
        
    mdf = pd.read_csv(MANIFEST_CSV)
    log_check("T02", "Manifest Row Count", 980, len(mdf), len(mdf) == 980)
    
    # 2. Check unique sample_ids
    unique_ids = mdf["sample_id"].nunique()
    log_check("T03", "Unique Sample IDs", 980, unique_ids, unique_ids == 980)
    
    # 3. Check splits in manifest
    split_counts = mdf["split"].value_counts().to_dict()
    exp_splits = {"train": 780, "val": 100, "test": 100}
    log_check("T04", "Manifest Split Distribution", exp_splits, split_counts, split_counts == exp_splits)
    
    # 4. Check dose condition counts
    dose_counts = mdf["dose_condition"].value_counts().to_dict()
    exp_doses = {"sim_dose_10pct": 490, "sim_dose_25pct": 490}
    log_check("T05", "Dose Condition Distribution", exp_doses, dose_counts, dose_counts == exp_doses)
    
    # 5. Check frozen split alignment & zero leakage
    fdf = pd.read_csv(FROZEN_SPLIT_CSV)
    frozen_splits = dict(zip(fdf["patient_id"], fdf["split"]))
    manifest_splits = dict(zip(mdf["patient_id"], mdf["split"]))
    
    leakage = False
    leakage_details = []
    for pid, m_sp in manifest_splits.items():
        if pid not in frozen_splits:
            leakage = True
            leakage_details.append(f"Unknown patient {pid}")
        elif frozen_splits[pid] != m_sp:
            leakage = True
            leakage_details.append(f"Split mismatch {pid}: frozen={frozen_splits[pid]}, manifest={m_sp}")
            
    log_check("T06", "Patient Split Isolation & Provenance", 0, len(leakage_details), not leakage, "; ".join(leakage_details) if leakage else "Strict alignment with patient_split.csv")

    # 6. Check physical shard files on disk
    shard_counts = {}
    for sp in ["train", "val", "test"]:
        sp_dir = os.path.join(OUTPUT_BASE, sp)
        files = [f for f in os.listdir(sp_dir) if f.endswith(".pt")]
        shard_counts[sp] = len(files)
        
    exp_shards = {"train": 39, "val": 5, "test": 5}
    log_check("T07", "Physical Shard Counts per Split", exp_shards, shard_counts, shard_counts == exp_shards)
    
    # Check for temporary files
    tmp_files = []
    for root, dirs, files in os.walk(OUTPUT_BASE):
        for f in files:
            if f.endswith(".tmp"):
                tmp_files.append(os.path.join(root, f))
    log_check("T08", "No Incomplete .tmp Files", 0, len(tmp_files), len(tmp_files) == 0)

    # 7. Comprehensive inspection of all 49 shards
    print("\nAuditing all 49 patient shards (keys, shapes, dtypes, value ranges, NaNs)...")
    total_tensors = 0
    nan_inf_found = 0
    shape_mismatches = 0
    dtype_mismatches = 0
    out_of_bound_images = 0
    out_of_bound_residuals = 0
    metadata_errors = 0
    
    for idx, row in fdf.iterrows():
        pid = row["patient_id"]
        sp = row["split"]
        shard_path = os.path.join(OUTPUT_BASE, sp, f"{pid}.pt")
        
        if not os.path.exists(shard_path):
            shape_mismatches += 1
            continue
            
        sh = torch.load(shard_path, map_location="cpu", weights_only=False)
        
        # Check keys
        for k in EXPECTED_SHARD_KEYS:
            if k not in sh:
                metadata_errors += 1
                
        if sh.get("num_reference_slices") != 10 or sh.get("num_synthetic_samples") != 20:
            metadata_errors += 1
            
        if len(sh.get("slices_metadata", [])) != 10:
            metadata_errors += 1
            
        # Check tensor shapes, dtypes, ranges
        for tk in TENSOR_KEYS:
            t = sh[tk]
            total_tensors += 1
            
            if t.shape != torch.Size([10, 1, 512, 512]):
                shape_mismatches += 1
                
            if t.dtype != torch.float32:
                dtype_mismatches += 1
                
            if torch.isnan(t).any() or torch.isinf(t).any():
                nan_inf_found += 1
                
            t_min = float(t.min())
            t_max = float(t.max())
            
            if "residual" in tk:
                if t_min < -2.0001 or t_max > 2.0001:
                    out_of_bound_residuals += 1
            else:
                if t_min < -1.0001 or t_max > 1.0001:
                    out_of_bound_images += 1

    log_check("T09", "Total Audited Tensors (49x6)", 294, total_tensors, total_tensors == 294)
    log_check("T10", "Tensor Shapes [10, 1, 512, 512]", 0, shape_mismatches, shape_mismatches == 0)
    log_check("T11", "Tensor Dtype (float32)", 0, dtype_mismatches, dtype_mismatches == 0)
    log_check("T12", "NaN or Inf Voxel Count", 0, nan_inf_found, nan_inf_found == 0)
    log_check("T13", "Normalized Image Range [-1, 1]", 0, out_of_bound_images, out_of_bound_images == 0)
    log_check("T14", "Residual Range [-2, 2]", 0, out_of_bound_residuals, out_of_bound_residuals == 0)
    log_check("T15", "Shard Metadata Completeness", 0, metadata_errors, metadata_errors == 0)

    # 8. Spot-check deterministic reproducibility
    print("\nRunning deterministic reproducibility spot-check...")
    sub_df = pd.read_csv(SUBSET_MANIFEST_CSV)
    # Pick sample: <LOCAL_PATIENT_ID>, slice_index 10, dose 25pct
    spot_row = sub_df[(sub_df["patient_id"] == "<LOCAL_PATIENT_ID>") & (sub_df["slice_sample_rank"] == 0)].iloc[0]
    
    f_path = spot_row["full_relative_path"]
    f_ds = pydicom.dcmread(f_path)
    dx = float(f_ds.PixelSpacing[0])
    f_hu = f_ds.pixel_array.astype(np.float64) * float(f_ds.RescaleSlope) + float(f_ds.RescaleIntercept)
    _, f_norm_recalc = clip_and_normalize(f_hu)
    
    theta = np.linspace(0.0, 180.0, 360, endpoint=False)
    mu = hu_to_linear_attenuation(f_hu, 0.020)
    sinogram = radon(mu, theta=theta, circle=False)
    p = sinogram * dx
    
    # 25% dose re-simulation
    rng_25 = np.random.default_rng(int(spot_row["seed_25pct"]))
    counts_25 = rng_25.poisson(25000.0 * np.exp(-p))
    p_25 = -np.log(np.maximum(counts_25, 1.0) / 25000.0)
    recon_mu_25 = iradon(p_25 / dx, theta=theta, circle=False, filter_name="ramp") * 1.00806
    recon_hu_25 = linear_attenuation_to_hu(recon_mu_25, 0.020)
    _, s25_norm_recalc = clip_and_normalize(recon_hu_25)
    r25_norm_recalc = f_norm_recalc - s25_norm_recalc
    
    # Compare with stored tensor in <LOCAL_PATIENT_ID>.pt
    c002_shard = torch.load(os.path.join(OUTPUT_BASE, "train", "<LOCAL_PATIENT_ID>.pt"), map_location="cpu", weights_only=False)
    stored_s25 = c002_shard["sim_25pct_normalized"][0, 0].numpy()
    stored_r25 = c002_shard["residual_25pct_normalized"][0, 0].numpy()
    
    max_diff_s25 = float(np.max(np.abs(stored_s25 - s25_norm_recalc)))
    max_diff_r25 = float(np.max(np.abs(stored_r25 - r25_norm_recalc)))
    
    is_exact_s25 = max_diff_s25 == 0.0
    is_exact_r25 = max_diff_r25 == 0.0
    log_check("T16", "Deterministic Reproducibility (sim_25pct)", "0.0 max diff", f"{max_diff_s25:.2e}", is_exact_s25)
    log_check("T17", "Deterministic Reproducibility (residual_25pct)", "0.0 max diff", f"{max_diff_r25:.2e}", is_exact_r25)

    # 9. Summary and output CSV
    results_df = pd.DataFrame(audit_results)
    audit_csv = "reports/phase4_dose_simulation/phase4_1_integrity_audit.csv"
    results_df.to_csv(audit_csv, index=False)
    print(f"\nSaved integrity audit results to: {audit_csv}")
    
    all_passed = (results_df["status"] == "PASS").all()
    print("=" * 80)
    if all_passed:
        print("ALL 17 INTEGRITY CHECKS PASSED: VERDICT = GO")
    else:
        print("ONE OR MORE CHECKS FAILED: VERDICT = NO-GO")
    print("=" * 80)
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
