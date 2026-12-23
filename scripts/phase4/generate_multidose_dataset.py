#!/usr/bin/env python3
"""
MedRestore Gen — Phase 4.1: Controlled Multi-Dose Dataset Generation
Script: scripts/phase4/generate_multidose_dataset.py

Generates the deterministic 490-reference-slice multi-dose dataset (980 synthetic samples)
across all 49 patients (39 train, 5 val, 5 test; 10 slices each) at two experimental
incident photon-count settings (I0=25k and I0=10k).

Physics and Calibration:
- Monochromatic effective water attenuation mu_water = 0.020 mm^-1
- Pixel spacing physical integration p = radon(mu) * dx
- 360 projection angles over [0, 180) deg with circle=False
- Poisson transmission noise: N ~ Poisson(I0 * exp(-p))
- Clamped logarithmic estimator: p_hat = -ln(max(N, 1) / I0)
- FBP ramp reconstruction with global fixed calibration factor k_calib = 1.00806
- Canonical clipping [-1000, 1500] HU and [-1, 1] normalization

Features:
- Controlled multiprocessing (max_workers=3) for CPU/RAM safety
- Resumable: writes to .tmp then atomic renames; skips already completed shards
- Full provenance manifest generation: datasets/processed/phase4_multidose/dataset_manifest.csv
"""

import os
import sys
import gc
import time
import psutil
import numpy as np
import pandas as pd
import pydicom
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed
from skimage.transform import radon, iradon
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

MANIFEST_PATH = "reports/phase4_dose_simulation/subset_sampling_manifest.csv"
OUTPUT_BASE = "datasets/processed/phase4_multidose"

MU_WATER_MM = 0.020
NUM_ANGLES = 360
FBP_FILTER = "ramp"
CALIB_FACTOR = 1.00806
I0_25PCT = 25000.0
I0_10PCT = 10000.0
HU_MIN = -1000.0
HU_MAX = 1500.0

def hu_to_linear_attenuation(hu, mu_water=MU_WATER_MM):
    mu = mu_water * (1.0 + hu / 1000.0)
    return np.clip(mu, 0.0, None)

def linear_attenuation_to_hu(mu, mu_water=MU_WATER_MM):
    return (mu / mu_water - 1.0) * 1000.0

def clip_and_normalize(hu, hu_min=HU_MIN, hu_max=HU_MAX):
    clipped = np.clip(hu, hu_min, hu_max)
    normalized = 2.0 * ((clipped - hu_min) / (hu_max - hu_min)) - 1.0
    return clipped.astype(np.float32), normalized.astype(np.float32)

def process_patient_shard(pid, pt_records, split, out_dir):
    """
    Process a single patient (10 slices) and generate:
    - full_dose_normalized [10, 1, 512, 512]
    - native_low_dose_normalized [10, 1, 512, 512]
    - sim_25pct_normalized [10, 1, 512, 512]
    - sim_10pct_normalized [10, 1, 512, 512]
    - residual_25pct_normalized [10, 1, 512, 512]
    - residual_10pct_normalized [10, 1, 512, 512]
    - metadata list
    Returns list of 20 manifest records (10 slices x 2 doses).
    """
    t_start = time.time()
    shard_file = os.path.join(out_dir, split, f"{pid}.pt")
    tmp_file = shard_file + ".tmp"
    
    # Check if shard already exists and is valid
    if os.path.exists(shard_file):
        try:
            sh = torch.load(shard_file, map_location="cpu", weights_only=False)
            if sh.get("num_reference_slices") == 10 and sh.get("num_synthetic_samples") == 20:
                # Reconstruct manifest rows from saved metadata
                meta_rows = []
                for m in sh["slices_metadata"]:
                    meta_rows.append(m["record_25pct"])
                    meta_rows.append(m["record_10pct"])
                return pid, True, len(meta_rows), 0.0, meta_rows
        except Exception:
            pass # Re-generate if corrupted
            
    os.makedirs(os.path.join(out_dir, split), exist_ok=True)
    
    theta = np.linspace(0.0, 180.0, NUM_ANGLES, endpoint=False)
    
    f_norm_list = []
    l_norm_list = []
    s25_norm_list = []
    s10_norm_list = []
    r25_norm_list = []
    r10_norm_list = []
    slices_metadata = []
    manifest_records = []
    
    # Sort slices by index
    pt_records = sorted(pt_records, key=lambda x: x["slice_index"])
    
    for rank_idx, r in enumerate(pt_records):
        s_idx = r["slice_index"]
        z_pos = r["slice_position_mm"]
        df_target = r["depth_fraction"]
        f_path = r["full_relative_path"]
        l_path = r["low_relative_path"]
        seed_25 = int(r["seed_25pct"])
        seed_10 = int(r["seed_10pct"])
        f_sop = r["full_sop_uid"]
        l_sop = r["low_sop_uid"]
        
        # 1. Read DICOMs
        f_ds = pydicom.dcmread(f_path)
        l_ds = pydicom.dcmread(l_path)
        dx = float(f_ds.PixelSpacing[0])
        dy = float(f_ds.PixelSpacing[1])
        st = float(getattr(f_ds, "SliceThickness", 1.5))
        
        f_hu = f_ds.pixel_array.astype(np.float64) * float(f_ds.RescaleSlope) + float(f_ds.RescaleIntercept)
        l_hu = l_ds.pixel_array.astype(np.float64) * float(l_ds.RescaleSlope) + float(l_ds.RescaleIntercept)
        
        # Canonical clipping & normalization
        _, f_norm = clip_and_normalize(f_hu)
        _, l_norm = clip_and_normalize(l_hu)
        
        # 2. Forward Radon projection
        mu = hu_to_linear_attenuation(f_hu)
        sinogram = radon(mu, theta=theta, circle=False)
        p = sinogram * dx
        
        # 3. Simulate 25% dose (I0=25000)
        rng_25 = np.random.default_rng(seed_25)
        counts_25 = rng_25.poisson(I0_25PCT * np.exp(-p))
        zero_cnt_25 = float(np.sum(counts_25 == 0))
        p_25 = -np.log(np.maximum(counts_25, 1.0) / I0_25PCT)
        recon_mu_25 = iradon(p_25 / dx, theta=theta, circle=False, filter_name=FBP_FILTER) * CALIB_FACTOR
        recon_hu_25 = linear_attenuation_to_hu(recon_mu_25)
        _, s25_norm = clip_and_normalize(recon_hu_25)
        r25_norm = f_norm - s25_norm
        
        # 4. Simulate 10% dose (I0=10000)
        rng_10 = np.random.default_rng(seed_10)
        counts_10 = rng_10.poisson(I0_10PCT * np.exp(-p))
        zero_cnt_10 = float(np.sum(counts_10 == 0))
        p_10 = -np.log(np.maximum(counts_10, 1.0) / I0_10PCT)
        recon_mu_10 = iradon(p_10 / dx, theta=theta, circle=False, filter_name=FBP_FILTER) * CALIB_FACTOR
        recon_hu_10 = linear_attenuation_to_hu(recon_mu_10)
        _, s10_norm = clip_and_normalize(recon_hu_10)
        r10_norm = f_norm - s10_norm
        
        # Compute slice quality metrics (body mask > -900 HU)
        body_mask = f_hu > -900.0
        mae_25 = float(np.mean(np.abs(recon_hu_25[body_mask] - f_hu[body_mask])))
        rmse_25 = float(np.sqrt(np.mean((recon_hu_25[body_mask] - f_hu[body_mask])**2)))
        psnr_25 = float(compute_psnr(f_norm, s25_norm, data_range=2.0))
        ssim_25 = float(compute_ssim(f_norm, s25_norm, data_range=2.0))
        
        mae_10 = float(np.mean(np.abs(recon_hu_10[body_mask] - f_hu[body_mask])))
        rmse_10 = float(np.sqrt(np.mean((recon_hu_10[body_mask] - f_hu[body_mask])**2)))
        psnr_10 = float(compute_psnr(f_norm, s10_norm, data_range=2.0))
        ssim_10 = float(compute_ssim(f_norm, s10_norm, data_range=2.0))
        
        # Append to patient tensor lists
        f_norm_list.append(torch.from_numpy(f_norm).unsqueeze(0))
        l_norm_list.append(torch.from_numpy(l_norm).unsqueeze(0))
        s25_norm_list.append(torch.from_numpy(s25_norm).unsqueeze(0))
        s10_norm_list.append(torch.from_numpy(s10_norm).unsqueeze(0))
        r25_norm_list.append(torch.from_numpy(r25_norm).unsqueeze(0))
        r10_norm_list.append(torch.from_numpy(r10_norm).unsqueeze(0))
        
        rec_25 = {
            "sample_id": f"{pid}_sl{s_idx:03d}_dose25",
            "patient_id": pid,
            "split": split,
            "slice_index": s_idx,
            "slice_sample_rank": rank_idx,
            "slice_position_mm": z_pos,
            "depth_fraction": df_target,
            "dose_condition": "sim_dose_25pct",
            "dose_fraction": 0.25,
            "incident_photons_I0": I0_25PCT,
            "seed": seed_25,
            "zero_counts_pct": float(100.0 * zero_cnt_25 / counts_25.size),
            "full_sop_uid": f_sop,
            "low_sop_uid": l_sop,
            "full_relative_path": f_path,
            "low_relative_path": l_path,
            "shard_path": os.path.relpath(shard_file, "."),
            "tensor_slice_index": rank_idx,
            "mae_body_hu": mae_25,
            "rmse_body_hu": rmse_25,
            "psnr_db": psnr_25,
            "ssim": ssim_25
        }
        
        rec_10 = {
            "sample_id": f"{pid}_sl{s_idx:03d}_dose10",
            "patient_id": pid,
            "split": split,
            "slice_index": s_idx,
            "slice_sample_rank": rank_idx,
            "slice_position_mm": z_pos,
            "depth_fraction": df_target,
            "dose_condition": "sim_dose_10pct",
            "dose_fraction": 0.10,
            "incident_photons_I0": I0_10PCT,
            "seed": seed_10,
            "zero_counts_pct": float(100.0 * zero_cnt_10 / counts_10.size),
            "full_sop_uid": f_sop,
            "low_sop_uid": l_sop,
            "full_relative_path": f_path,
            "low_relative_path": l_path,
            "shard_path": os.path.relpath(shard_file, "."),
            "tensor_slice_index": rank_idx,
            "mae_body_hu": mae_10,
            "rmse_body_hu": rmse_10,
            "psnr_db": psnr_10,
            "ssim": ssim_10
        }
        
        manifest_records.append(rec_25)
        manifest_records.append(rec_10)
        
        slices_metadata.append({
            "slice_index": s_idx,
            "slice_sample_rank": rank_idx,
            "slice_position_mm": z_pos,
            "depth_fraction": df_target,
            "pixel_spacing_mm": [dx, dy],
            "slice_thickness_mm": st,
            "full_sop_uid": f_sop,
            "low_sop_uid": l_sop,
            "full_relative_path": f_path,
            "low_relative_path": l_path,
            "record_25pct": rec_25,
            "record_10pct": rec_10
        })

    # Stack patient tensors: [10, 1, 512, 512]
    patient_shard_data = {
        "patient_id": pid,
        "split": split,
        "num_reference_slices": 10,
        "num_synthetic_samples": 20,
        "hu_window": [HU_MIN, HU_MAX],
        "norm_range": [-1.0, 1.0],
        "full_dose_normalized": torch.stack(f_norm_list, dim=0),
        "native_low_dose_normalized": torch.stack(l_norm_list, dim=0),
        "sim_25pct_normalized": torch.stack(s25_norm_list, dim=0),
        "sim_10pct_normalized": torch.stack(s10_norm_list, dim=0),
        "residual_25pct_normalized": torch.stack(r25_norm_list, dim=0),
        "residual_10pct_normalized": torch.stack(r10_norm_list, dim=0),
        "slices_metadata": slices_metadata
    }
    
    # Atomic save
    torch.save(patient_shard_data, tmp_file)
    os.replace(tmp_file, shard_file)
    
    elapsed = time.time() - t_start
    del patient_shard_data, f_norm_list, l_norm_list, s25_norm_list, s10_norm_list
    gc.collect()
    
    return pid, False, len(manifest_records), elapsed, manifest_records

def main():
    print("=" * 80)
    print("MEDRESTORE GEN — PHASE 4.1: MULTI-DOSE DATASET GENERATION")
    print("=" * 80)
    
    start_total_time = time.time()
    sub_df = pd.read_csv(MANIFEST_PATH)
    print(f"Loaded subset manifest from: {MANIFEST_PATH}")
    print(f"Total reference slices: {len(sub_df)}")
    
    patients = sub_df["patient_id"].unique().tolist()
    print(f"Total patients to generate: {len(patients)}")
    
    # Group records by patient
    patient_tasks = []
    for pid in patients:
        pt_rows = sub_df[sub_df["patient_id"] == pid].to_dict("records")
        sp = pt_rows[0]["split"]
        patient_tasks.append((pid, pt_rows, sp, OUTPUT_BASE))
        
    print(f"Target output directory: {OUTPUT_BASE}")
    for sp in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUTPUT_BASE, sp), exist_ok=True)
        
    # Controlled multiprocessing
    MAX_WORKERS = 3
    print(f"Executing with {MAX_WORKERS} parallel worker processes for RAM and CPU safety...")
    
    all_manifest_records = []
    completed_pts = 0
    total_pts = len(patient_tasks)
    
    # Process with executor
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_patient_shard, pid, pt_rec, sp, OUTPUT_BASE): pid 
                   for pid, pt_rec, sp, _ in patient_tasks}
        
        for future in as_completed(futures):
            pid = futures[future]
            try:
                p_id, was_cached, n_rec, elapsed, m_records = future.result()
                completed_pts += 1
                all_manifest_records.extend(m_records)
                cache_str = "[CACHED]" if was_cached else f"[{elapsed:.1f}s]"
                print(f"[{completed_pts:2d}/{total_pts:2d}] Patient {p_id} complete {cache_str} -> {n_rec} samples")
            except Exception as e:
                print(f"[ERROR] Failed processing patient {pid}: {e}")
                sys.exit(1)

    total_time = time.time() - start_total_time
    print(f"\nAll {total_pts} patient shards successfully generated in {total_time:.1f} seconds ({total_time/60:.2f} minutes).")
    
    # 4. Save dataset manifest
    manifest_df = pd.DataFrame(all_manifest_records)
    # Sort manifest for deterministic output
    manifest_df = manifest_df.sort_values(["split", "patient_id", "slice_index", "dose_condition"]).reset_index(drop=True)
    manifest_out = os.path.join(OUTPUT_BASE, "dataset_manifest.csv")
    manifest_df.to_csv(manifest_out, index=False)
    print(f"Saved complete dataset manifest: {manifest_out} ({len(manifest_df)} samples)")
    
    # Print verification summary
    print("\n" + "=" * 80)
    print("DATASET MANIFEST SUMMARY:")
    print("=" * 80)
    print("Samples per split:\n", manifest_df["split"].value_counts())
    print("\nSamples per dose condition:\n", manifest_df["dose_condition"].value_counts())
    print("\nSample metric averages:")
    print(manifest_df.groupby("dose_condition")[["mae_body_hu", "rmse_body_hu", "psnr_db", "ssim"]].mean().round(2))
    print("=" * 80)

if __name__ == "__main__":
    main()
