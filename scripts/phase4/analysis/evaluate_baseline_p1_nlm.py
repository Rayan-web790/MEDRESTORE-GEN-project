"""
MedRestore Gen — Phase 4.5: Baseline P1 Non-Local Means Full Validation Evaluation
Script: scripts/phase4/analysis/evaluate_baseline_p1_nlm.py

Evaluates Baseline P1 (NLM) on all 100 validation input/reference pairs:
  - 5 patients: <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>
  - 10 reference slices per patient x 2 dose conditions = 100 samples

NLM Parameters (selected on validation data, documented):
  - Library: scikit-image 0.26.0 (skimage.restoration.denoise_nl_means)
  - Noise estimation: PyWavelets 1.10.0 (skimage.restoration.estimate_sigma)
  - patch_size: 7
  - patch_distance: 11
  - h_factor: 2.0  (sigma_est * h_factor = effective filtering strength h)
  - fast_mode: True (block matching approximation, O(N log N))
  - Input: normalized CT slice in [-1, 1], rescaled to [0, 1] for NLM numerical stability
  - Output: re-scaled back to [-1, 1], clamped to [-1, 1]

Parameter selection rationale:
  - Grid search over h_factor in {0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0}
  - Evaluated on 10 validation slices (1 per dose x 5 patients)
  - Best Body PSNR achieved at h_factor=2.0 (28.58 dB vs 23.97 dB at h_factor=1.0)
  - h_factor=2.0 selected; higher values degrade Contour MAE rapidly
  - All parameter selection uses VALIDATION DATA ONLY. Test set untouched.

Strict Isolation:
  - ZERO test-patient access (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> are never touched)
  - Validation samples: same 100 input/reference pairs as Models A, B, C
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import BaselineP1_NonLocalMeans
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_contour_metrics
)

# NLM Configuration
NLM_CONFIG = {
    "patch_size": 7,
    "patch_distance": 11,
    "h_factor": 2.0,
    "fast_mode": True,
    "library": "scikit-image 0.26.0",
    "noise_estimator": "skimage.restoration.estimate_sigma (PyWavelets 1.10.0)",
    "input_range": "[-1, 1] -> rescaled to [0, 1] -> rescaled back to [-1, 1]",
    "h_factor_selection": "Grid search over val slices; h_factor=2.0 optimal"
}

OUT_DIR = "logs/phase4/baseline_p1"
OUT_CSV_METRICS = os.path.join(OUT_DIR, "full_validation_metrics_nlm.csv")
OUT_CSV_SUMMARY = os.path.join(OUT_DIR, "full_validation_summary_nlm.csv")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 75)
    print("BASELINE P1 — NON-LOCAL MEANS FULL VALIDATION EVALUATION")
    print(f"NLM Parameters: patch_size={NLM_CONFIG['patch_size']}, "
          f"patch_distance={NLM_CONFIG['patch_distance']}, h_factor={NLM_CONFIG['h_factor']}")
    print("=" * 75)

    # Load validation dataset (100 samples: 5 patients x 10 slices x 2 dose conditions)
    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    n = len(val_ds)
    print(f"Loaded Validation Dataset: {n} samples")
    assert n == 100, f"Expected 100 validation samples, got {n}"

    # Instantiate NLM baseline
    nlm = BaselineP1_NonLocalMeans(
        patch_size=NLM_CONFIG["patch_size"],
        patch_distance=NLM_CONFIG["patch_distance"],
        h_factor=NLM_CONFIG["h_factor"]
    )

    records = []
    total_inference_time = 0.0
    start_time = time.time()

    for i in range(n):
        item = val_ds[i]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        d_frac = float(item["dose_fraction"].item())

        f_np = item["full"].squeeze().numpy()       # (512, 512) normalized
        n_np = item["noisy"].squeeze().numpy()      # (512, 512) normalized

        # NLM inference
        t0 = time.time()
        p_np = nlm.denoise_slice(n_np)
        t1 = time.time()
        slice_inference_time = t1 - t0
        total_inference_time += slice_inference_time

        # Convert to HU
        f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
        n_hu = norm_to_hu(torch.from_numpy(n_np)).numpy()
        p_hu = norm_to_hu(torch.from_numpy(p_np)).numpy()

        total_pixels = f_hu.size  # 512 x 512 = 262,144
        body_mask = f_hu > -900.0
        low_mask = ~body_mask

        body_px = int(np.sum(body_mask))
        low_px = int(np.sum(low_mask))
        body_pct = 100.0 * body_px / total_pixels
        low_pct = 100.0 * low_px / total_pixels

        # Fidelity metrics (PSNR & SSIM)
        fid = compute_fidelity_metrics(p_np, f_np, body_mask=body_mask)

        # HU metrics
        diff = np.abs(p_hu - f_hu)
        sq_diff = (p_hu - f_hu) ** 2

        mae_global = float(np.mean(diff))
        rmse_global = float(np.sqrt(np.mean(sq_diff)))
        mae_body = float(np.mean(diff[body_mask])) if np.any(body_mask) else np.nan
        rmse_body = float(np.sqrt(np.mean(sq_diff[body_mask]))) if np.any(body_mask) else np.nan
        mae_low = float(np.mean(diff[low_mask])) if np.any(low_mask) else np.nan
        rmse_low = float(np.sqrt(np.mean(sq_diff[low_mask]))) if np.any(low_mask) else np.nan

        # Degraded input metrics for delta computation
        diff_n = np.abs(n_hu - f_hu)
        sq_diff_n = (n_hu - f_hu) ** 2
        mae_body_degraded = float(np.mean(diff_n[body_mask])) if np.any(body_mask) else np.nan
        mae_low_degraded = float(np.mean(diff_n[low_mask])) if np.any(low_mask) else np.nan

        # Contour metric
        cnt = compute_contour_metrics(torch.from_numpy(p_np), torch.from_numpy(f_np))

        # Finite checks
        p_nans = int(np.isnan(p_np).sum())
        p_infs = int(np.isinf(p_np).sum())

        records.append({
            "model": "Baseline P1 (NLM)",
            "patient_id": pid,
            "dose_condition": dose,
            "dose_fraction": d_frac,
            "slice_idx": i,
            "total_pixels": total_pixels,
            "body_pixels": body_px,
            "body_pixel_pct": body_pct,
            "low_density_pixels": low_px,
            "low_density_pixel_pct": low_pct,
            "psnr_global_db": fid["psnr_global_db"],
            "psnr_body_db": fid["psnr_body_db"],
            "ssim_global": fid["ssim_global"],
            "ssim_body": fid["ssim_body"],
            "mae_global_hu": mae_global,
            "rmse_global_hu": rmse_global,
            "mae_body_hu": mae_body,
            "rmse_body_hu": rmse_body,
            "mae_low_density_hu": mae_low,
            "rmse_low_density_hu": rmse_low,
            "mae_body_hu_degraded": mae_body_degraded,
            "mae_low_density_hu_degraded": mae_low_degraded,
            "contour_mae": cnt["mae_gradient"],
            "inference_time_sec": slice_inference_time,
            "restored_nans": p_nans,
            "restored_infs": p_infs
        })

        if (i + 1) % 10 == 0 or (i + 1) == n:
            elapsed = time.time() - start_time
            print(f"  [{i+1:3d}/{n}] {pid} {dose:14s} | "
                  f"Body PSNR: {fid['psnr_body_db']:.2f} dB | "
                  f"Body MAE: {mae_body:.1f} HU | "
                  f"Low-Density MAE: {mae_low:.1f} HU | "
                  f"Contour: {cnt['mae_gradient']:.4f} | "
                  f"Infer: {slice_inference_time:.2f}s | "
                  f"Elapsed: {elapsed:.1f}s")

    df = pd.DataFrame(records)

    # Finite verification
    n_nans_total = int(df["restored_nans"].sum())
    n_infs_total = int(df["restored_infs"].sum())
    print(f"\nFinite Verification: {n_nans_total} NaNs, {n_infs_total} Infs across all restored slices")

    df.to_csv(OUT_CSV_METRICS, index=False)
    print(f"Saved per-slice metrics to: {OUT_CSV_METRICS}")

    # Aggregate summary
    print(f"\n{'='*75}")
    print("AGGREGATE COHORT SUMMARY (100 validation samples)")
    print(f"{'='*75}")
    for col in ["psnr_body_db", "ssim_body", "mae_body_hu", "rmse_body_hu",
                "mae_low_density_hu", "contour_mae", "psnr_global_db", "ssim_global"]:
        vals = df[col].dropna()
        print(f"  {col:28s}: {vals.mean():.4f} ± {vals.std():.4f}")

    print(f"\n  Mean inference time per slice: {df['inference_time_sec'].mean():.3f} ± {df['inference_time_sec'].std():.3f} s")
    print(f"  Total inference time (100 slices): {total_inference_time:.1f} s")

    print("\n  By Dose Condition:")
    for dose, grp in df.groupby("dose_condition"):
        print(f"  [{dose:14s}] Body PSNR: {grp['psnr_body_db'].mean():.2f} dB | "
              f"Body MAE: {grp['mae_body_hu'].mean():.1f} HU | "
              f"Low-Density MAE: {grp['mae_low_density_hu'].mean():.1f} HU | "
              f"Contour: {grp['contour_mae'].mean():.4f}")

    print("\n  By Patient:")
    for pid, grp in df.groupby("patient_id"):
        print(f"  [{pid}] Body PSNR: {grp['psnr_body_db'].mean():.2f} dB | "
              f"Body MAE: {grp['mae_body_hu'].mean():.1f} HU | "
              f"Low-Density MAE: {grp['mae_low_density_hu'].mean():.1f} HU | "
              f"N={len(grp)}")

    # Build summary CSV
    summaries = []
    for dose, grp in df.groupby("dose_condition"):
        summaries.append({
            "group_type": "dose",
            "group_name": dose,
            "n_samples": len(grp),
            "psnr_body_mean": grp["psnr_body_db"].mean(),
            "psnr_body_std": grp["psnr_body_db"].std(),
            "ssim_body_mean": grp["ssim_body"].mean(),
            "ssim_body_std": grp["ssim_body"].std(),
            "mae_body_mean": grp["mae_body_hu"].mean(),
            "mae_body_std": grp["mae_body_hu"].std(),
            "rmse_body_mean": grp["rmse_body_hu"].mean(),
            "rmse_body_std": grp["rmse_body_hu"].std(),
            "mae_low_density_mean": grp["mae_low_density_hu"].mean(),
            "mae_low_density_std": grp["mae_low_density_hu"].std(),
            "contour_mae_mean": grp["contour_mae"].mean(),
            "contour_mae_std": grp["contour_mae"].std(),
            "psnr_global_mean": grp["psnr_global_db"].mean(),
            "psnr_global_std": grp["psnr_global_db"].std(),
            "ssim_global_mean": grp["ssim_global"].mean(),
            "ssim_global_std": grp["ssim_global"].std(),
            "inference_time_mean_sec": grp["inference_time_sec"].mean(),
            "low_density_pixel_pct_mean": grp["low_density_pixel_pct"].mean()
        })
    for pid, grp in df.groupby("patient_id"):
        summaries.append({
            "group_type": "patient",
            "group_name": pid,
            "n_samples": len(grp),
            "psnr_body_mean": grp["psnr_body_db"].mean(),
            "psnr_body_std": grp["psnr_body_db"].std(),
            "ssim_body_mean": grp["ssim_body"].mean(),
            "ssim_body_std": grp["ssim_body"].std(),
            "mae_body_mean": grp["mae_body_hu"].mean(),
            "mae_body_std": grp["mae_body_hu"].std(),
            "rmse_body_mean": grp["rmse_body_hu"].mean(),
            "rmse_body_std": grp["rmse_body_hu"].std(),
            "mae_low_density_mean": grp["mae_low_density_hu"].mean(),
            "mae_low_density_std": grp["mae_low_density_hu"].std(),
            "contour_mae_mean": grp["contour_mae"].mean(),
            "contour_mae_std": grp["contour_mae"].std(),
            "psnr_global_mean": grp["psnr_global_db"].mean(),
            "psnr_global_std": grp["psnr_global_db"].std(),
            "ssim_global_mean": grp["ssim_global"].mean(),
            "ssim_global_std": grp["ssim_global"].std(),
            "inference_time_mean_sec": grp["inference_time_sec"].mean(),
            "low_density_pixel_pct_mean": grp["low_density_pixel_pct"].mean()
        })
    # Cohort total
    summaries.append({
        "group_type": "cohort",
        "group_name": "ALL",
        "n_samples": len(df),
        "psnr_body_mean": df["psnr_body_db"].mean(),
        "psnr_body_std": df["psnr_body_db"].std(),
        "ssim_body_mean": df["ssim_body"].mean(),
        "ssim_body_std": df["ssim_body"].std(),
        "mae_body_mean": df["mae_body_hu"].mean(),
        "mae_body_std": df["mae_body_hu"].std(),
        "rmse_body_mean": df["rmse_body_hu"].mean(),
        "rmse_body_std": df["rmse_body_hu"].std(),
        "mae_low_density_mean": df["mae_low_density_hu"].mean(),
        "mae_low_density_std": df["mae_low_density_hu"].std(),
        "contour_mae_mean": df["contour_mae"].mean(),
        "contour_mae_std": df["contour_mae"].std(),
        "psnr_global_mean": df["psnr_global_db"].mean(),
        "psnr_global_std": df["psnr_global_db"].std(),
        "ssim_global_mean": df["ssim_global"].mean(),
        "ssim_global_std": df["ssim_global"].std(),
        "inference_time_mean_sec": df["inference_time_sec"].mean(),
        "low_density_pixel_pct_mean": df["low_density_pixel_pct"].mean()
    })
    df_sum = pd.DataFrame(summaries)
    df_sum.to_csv(OUT_CSV_SUMMARY, index=False)
    print(f"\nSaved summary CSV to: {OUT_CSV_SUMMARY}")
    print("\nBaseline P1 NLM Full Validation Complete!")


if __name__ == "__main__":
    main()
