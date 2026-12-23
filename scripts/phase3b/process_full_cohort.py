#!/usr/bin/env python3
"""
Phase 3B: Full-Cohort Dataset Processing Script
Processes all 49 patients (17,010 matched full-dose / low-dose pairs) from raw DICOMs.
Deterministic canonical preprocessing:
  HU_clipped = clip(stored * slope + intercept, -1000, 1500)
  x_normalized = 2 * ((HU_clipped + 1000) / 2500) - 1  in [-1, 1]
  R_HU = full_clipped - low_clipped
  R_normalized = full_normalized - low_normalized in [-2, 2]
Shards dataset by patient into datasets/processed/phase3b/<split>/<patient_id>.pt.
Produces complete manifests mapping every sample to original DICOMs.
"""

import os
import sys
import time
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import pydicom
import torch

# Constants
HU_MIN = -1000.0
HU_MAX = 1500.0
HU_WIDTH = HU_MAX - HU_MIN  # 2500.0
NORM_SCALE = 1250.0

DATA_ROOT = "datasets/processed/phase3b"
SPLITS = ["train", "val", "test"]
for s in SPLITS:
    os.makedirs(os.path.join(DATA_ROOT, s), exist_ok=True)
os.makedirs("reports/phase_3b", exist_ok=True)

# Set up logging
log_file = "reports/phase_3b/phase3b_processing.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("Phase3B")

def process_patient(patient_info, pairs_df):
    """
    Process all slices for a single patient and save shard.
    """
    pid = patient_info["patient_id"]
    split = patient_info["split"]
    expected_slices = int(patient_info["num_matched_slices"])
    
    t0 = time.time()
    pt_pairs = pairs_df[pairs_df["patient_id"] == pid].sort_values("full_slice_position").reset_index(drop=True)
    actual_slices = len(pt_pairs)
    
    if actual_slices != expected_slices:
        logger.error(f"Patient {pid}: slice count mismatch! Expected {expected_slices}, found {actual_slices}")
        return None, []
        
    full_tensors = []
    low_tensors = []
    res_tensors = []
    slice_records = []
    
    # Track patient-level metrics
    clip_lo_full_count = 0
    clip_hi_full_count = 0
    clip_lo_low_count = 0
    clip_hi_low_count = 0
    total_pixels_patient = actual_slices * 512 * 512
    
    for slice_idx, r in pt_pairs.iterrows():
        pair_id = f"{pid}_{slice_idx:04d}"
        f_path = r["full_relative_path"]
        l_path = r["low_relative_path"]
        
        # Read DICOM headers & pixel data
        f_ds = pydicom.dcmread(f_path)
        l_ds = pydicom.dcmread(l_path)
        
        # Verify geometry
        rows_f, cols_f = int(f_ds.Rows), int(f_ds.Columns)
        rows_l, cols_l = int(l_ds.Rows), int(l_ds.Columns)
        if (rows_f, cols_f) != (512, 512) or (rows_l, cols_l) != (512, 512):
            raise ValueError(f"Invalid dimensions for {pair_id}: full ({rows_f},{cols_f}), low ({rows_l},{cols_l})")
            
        f_ps = [float(x) for x in f_ds.PixelSpacing]
        l_ps = [float(x) for x in l_ds.PixelSpacing]
        f_iop = [float(x) for x in f_ds.ImageOrientationPatient]
        l_iop = [float(x) for x in l_ds.ImageOrientationPatient]
        f_ipp = [float(x) for x in f_ds.ImagePositionPatient]
        l_ipp = [float(x) for x in l_ds.ImagePositionPatient]
        
        ps_diff = float(np.linalg.norm(np.array(f_ps) - np.array(l_ps)))
        iop_diff = float(np.linalg.norm(np.array(f_iop) - np.array(l_iop)))
        ipp_diff = float(np.linalg.norm(np.array(f_ipp) - np.array(l_ipp)))
        
        for_f = str(getattr(f_ds, "FrameOfReferenceUID", "MISSING"))
        for_l = str(getattr(l_ds, "FrameOfReferenceUID", "MISSING"))
        for_match = (for_f == for_l)
        
        # Rescale parameters
        slope_f = float(f_ds.RescaleSlope)
        intercept_f = float(f_ds.RescaleIntercept)
        slope_l = float(l_ds.RescaleSlope)
        intercept_l = float(l_ds.RescaleIntercept)
        
        # Convert stored pixels to HU
        f_raw = f_ds.pixel_array.astype(np.float32)
        l_raw = l_ds.pixel_array.astype(np.float32)
        
        f_hu = f_raw * slope_f + intercept_f
        l_hu = l_raw * slope_l + intercept_l
        
        # Track clipping
        lo_f = np.sum(f_hu < HU_MIN)
        hi_f = np.sum(f_hu > HU_MAX)
        lo_l = np.sum(l_hu < HU_MIN)
        hi_l = np.sum(l_hu > HU_MAX)
        clip_lo_full_count += lo_f
        clip_hi_full_count += hi_f
        clip_lo_low_count += lo_l
        clip_hi_low_count += hi_l
        
        # Canonical clipping
        f_clip = np.clip(f_hu, HU_MIN, HU_MAX)
        l_clip = np.clip(l_hu, HU_MIN, HU_MAX)
        
        # Canonical normalization to [-1, 1]
        f_norm = 2.0 * ((f_clip + 1000.0) / 2500.0) - 1.0
        l_norm = 2.0 * ((l_clip + 1000.0) / 2500.0) - 1.0
        
        # Residuals
        res_hu = f_clip - l_clip
        res_norm = f_norm - l_norm
        
        # Integrity checks
        if not (np.all(np.isfinite(f_norm)) and np.all(np.isfinite(l_norm)) and np.all(np.isfinite(res_norm))):
            raise ValueError(f"Non-finite values found in {pair_id}")
            
        if f_norm.min() < -1.0 or f_norm.max() > 1.0 or l_norm.min() < -1.0 or l_norm.max() > 1.0:
            raise ValueError(f"Normalization bounds violated in {pair_id}")
            
        if np.max(np.abs(res_norm - (res_hu / NORM_SCALE))) > 1e-6:
            raise ValueError(f"Residual scaling identity violated in {pair_id}")
            
        # Regional residual metrics
        air_mask = f_clip < -700.0
        soft_mask = (f_clip >= -200.0) & (f_clip <= 200.0)
        bone_mask = f_clip > 200.0
        lung_mask = (f_clip >= -700.0) & (f_clip < -200.0)
        
        # Append tensors
        full_tensors.append(torch.from_numpy(f_norm).unsqueeze(0))
        low_tensors.append(torch.from_numpy(l_norm).unsqueeze(0))
        res_tensors.append(torch.from_numpy(res_norm).unsqueeze(0))
        
        # Record slice metadata
        slice_records.append({
            "pair_id": pair_id,
            "patient_id": pid,
            "split": split,
            "slice_index": slice_idx,
            "full_relative_path": f_path,
            "low_relative_path": l_path,
            "full_sop_uid": str(f_ds.SOPInstanceUID),
            "low_sop_uid": str(l_ds.SOPInstanceUID),
            "slice_position_mm": float(f_ipp[2]),
            "slice_thickness_mm": float(getattr(f_ds, "SliceThickness", 1.5)),
            "pixel_spacing_x_mm": f_ps[0],
            "pixel_spacing_y_mm": f_ps[1],
            "ipp_diff_mm": ipp_diff,
            "iop_diff_rad": iop_diff,
            "ps_diff_mm": ps_diff,
            "for_uid_full": for_f,
            "for_uid_low": for_l,
            "for_uid_match": for_match,
            "res_hu_mean": float(np.mean(res_hu)),
            "res_hu_std": float(np.std(res_hu)),
            "res_hu_median": float(np.median(res_hu)),
            "res_hu_min": float(np.min(res_hu)),
            "res_hu_max": float(np.max(res_hu)),
            "pct_pos": float(100.0 * np.mean(res_hu > 0)),
            "pct_neg": float(100.0 * np.mean(res_hu < 0)),
            "pct_zero": float(100.0 * np.mean(res_hu == 0)),
            "air_mean_hu": float(np.mean(res_hu[air_mask])) if np.any(air_mask) else 0.0,
            "lung_mean_hu": float(np.mean(res_hu[lung_mask])) if np.any(lung_mask) else 0.0,
            "soft_mean_hu": float(np.mean(res_hu[soft_mask])) if np.any(soft_mask) else 0.0,
            "bone_mean_hu": float(np.mean(res_hu[bone_mask])) if np.any(bone_mask) else 0.0,
            "clip_lo_pct_full": float(100.0 * lo_f / (512 * 512)),
            "clip_hi_pct_full": float(100.0 * hi_f / (512 * 512)),
            "clip_lo_pct_low": float(100.0 * lo_l / (512 * 512)),
            "clip_hi_pct_low": float(100.0 * hi_l / (512 * 512))
        })
        
    # Stack tensors: [N, 1, 512, 512]
    full_stacked = torch.stack(full_tensors)
    low_stacked = torch.stack(low_tensors)
    res_stacked = torch.stack(res_tensors)
    
    # Save patient shard
    shard_path = os.path.join(DATA_ROOT, split, f"{pid}.pt")
    shard_dict = {
        "patient_id": pid,
        "split": split,
        "num_slices": actual_slices,
        "pixel_spacing_mm": f_ps,
        "slice_thickness_mm": float(getattr(f_ds, "SliceThickness", 1.5)),
        "z_min_mm": float(pt_pairs["full_slice_position"].min()),
        "z_max_mm": float(pt_pairs["full_slice_position"].max()),
        "full_dose_normalized": full_stacked,
        "low_dose_normalized": low_stacked,
        "residual_normalized": res_stacked,
        "slices_metadata": slice_records
    }
    torch.save(shard_dict, shard_path)
    
    elapsed = time.time() - t0
    shard_size_mb = os.path.getsize(shard_path) / (1024 * 1024)
    logger.info(f"Saved patient {pid} ({split}): {actual_slices} slices, {shard_size_mb:.1f} MB in {elapsed:.1f}s")
    
    patient_summary = {
        "patient_id": pid,
        "split": split,
        "num_slices": actual_slices,
        "shard_path": shard_path,
        "shard_size_mb": shard_size_mb,
        "pixel_spacing_x_mm": f_ps[0],
        "pixel_spacing_y_mm": f_ps[1],
        "slice_thickness_mm": float(getattr(f_ds, "SliceThickness", 1.5)),
        "z_min_mm": float(pt_pairs["full_slice_position"].min()),
        "z_max_mm": float(pt_pairs["full_slice_position"].max()),
        "z_extent_mm": float(pt_pairs["full_slice_position"].max() - pt_pairs["full_slice_position"].min()),
        "res_mean_hu": float(np.mean([s["res_hu_mean"] for s in slice_records])),
        "res_std_hu": float(np.mean([s["res_hu_std"] for s in slice_records])),
        "soft_mean_hu": float(np.mean([s["soft_mean_hu"] for s in slice_records])),
        "air_mean_hu": float(np.mean([s["air_mean_hu"] for s in slice_records])),
        "bone_mean_hu": float(np.mean([s["bone_mean_hu"] for s in slice_records])),
        "lung_mean_hu": float(np.mean([s["lung_mean_hu"] for s in slice_records])),
        "clip_full_lo_pct": float(100.0 * clip_lo_full_count / total_pixels_patient),
        "clip_full_hi_pct": float(100.0 * clip_hi_full_count / total_pixels_patient),
        "clip_low_lo_pct": float(100.0 * clip_lo_low_count / total_pixels_patient),
        "clip_low_hi_pct": float(100.0 * clip_hi_low_count / total_pixels_patient),
        "processing_time_sec": elapsed
    }
    
    return patient_summary, slice_records

def main():
    start_time = time.time()
    logger.info("=" * 70)
    logger.info("PHASE 3B: FULL-COHORT DATASET PROCESSING INITIATED")
    logger.info("=" * 70)
    
    # Load manifests
    patient_split_df = pd.read_csv("datasets/manifests/patient_split.csv")
    train_pairs_df = pd.read_csv("datasets/manifests/train_pairs.csv")
    val_pairs_df = pd.read_csv("datasets/manifests/val_pairs.csv")
    test_pairs_df = pd.read_csv("datasets/manifests/test_pairs.csv")
    
    pairs_by_split = {
        "train": train_pairs_df,
        "val": val_pairs_df,
        "test": test_pairs_df
    }
    
    total_expected_slices = int(patient_split_df["num_matched_slices"].sum())
    logger.info(f"Target cohort: {len(patient_split_df)} patients across {len(SPLITS)} splits.")
    logger.info(f"Total target slice pairs: {total_expected_slices}")
    
    # Process patients concurrently with 4 worker threads
    patient_summaries = []
    all_slice_records = []
    
    tasks = []
    for _, pt_row in patient_split_df.iterrows():
        s = pt_row["split"]
        tasks.append((pt_row.to_dict(), pairs_by_split[s]))
        
    logger.info(f"Spawning ThreadPoolExecutor with 4 workers...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_patient, pt_info, df): pt_info["patient_id"] for pt_info, df in tasks}
        completed = 0
        for future in as_completed(futures):
            pid = futures[future]
            try:
                pt_summary, slice_recs = future.result()
                if pt_summary is not None:
                    patient_summaries.append(pt_summary)
                    all_slice_records.extend(slice_recs)
                    completed += 1
                    logger.info(f"Progress: [{completed}/{len(patient_split_df)}] patients completed.")
            except Exception as e:
                logger.error(f"Patient {pid} failed with exception: {e}", exc_info=True)
                raise e
                
    # Compile manifests
    logger.info("\nCompiling full-cohort manifests...")
    patient_manifest_df = pd.DataFrame(patient_summaries).sort_values(["split", "patient_id"]).reset_index(drop=True)
    patient_manifest_path = os.path.join(DATA_ROOT, "patient_level_manifest.csv")
    patient_manifest_df.to_csv(patient_manifest_path, index=False)
    logger.info(f"Saved patient-level manifest: {patient_manifest_path} ({len(patient_manifest_df)} patients)")
    
    pairs_manifest_df = pd.DataFrame(all_slice_records).sort_values(["split", "patient_id", "slice_index"]).reset_index(drop=True)
    pairs_manifest_path = os.path.join(DATA_ROOT, "full_cohort_pairs_manifest.csv")
    pairs_manifest_df.to_csv(pairs_manifest_path, index=False)
    logger.info(f"Saved full-cohort pairs manifest: {pairs_manifest_path} ({len(pairs_manifest_df)} pairs)")
    
    # Split-level statistics
    split_summary = pairs_manifest_df.groupby("split").agg({
        "pair_id": "count",
        "patient_id": "nunique",
        "res_hu_mean": "mean",
        "res_hu_std": "mean",
        "air_mean_hu": "mean",
        "soft_mean_hu": "mean",
        "bone_mean_hu": "mean",
        "lung_mean_hu": "mean",
        "pct_pos": "mean",
        "pct_neg": "mean",
        "pct_zero": "mean",
        "clip_lo_pct_full": "mean",
        "clip_hi_pct_full": "mean",
        "clip_lo_pct_low": "mean",
        "clip_hi_pct_low": "mean"
    }).rename(columns={"pair_id": "total_slices", "patient_id": "total_patients"}).reset_index()
    
    split_summary_path = "reports/phase_3b/split_statistical_summary.csv"
    split_summary.to_csv(split_summary_path, index=False)
    logger.info(f"Saved split statistical summary: {split_summary_path}")
    
    total_time = time.time() - start_time
    total_size_gb = sum([p["shard_size_mb"] for p in patient_summaries]) / 1024.0
    logger.info("=" * 70)
    logger.info("PHASE 3B PROCESSING COMPLETE")
    logger.info(f"Total processed slices: {len(pairs_manifest_df)} / {total_expected_slices}")
    logger.info(f"Total processed patients: {len(patient_manifest_df)} / 49")
    logger.info(f"Total dataset storage: {total_size_gb:.2f} GB")
    logger.info(f"Total execution time: {total_time / 60.0:.2f} minutes")
    logger.info("=" * 70)

if __name__ == "__main__":
    main()

