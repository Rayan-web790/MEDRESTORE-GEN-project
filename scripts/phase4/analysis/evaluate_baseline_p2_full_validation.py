"""
MedRestore Gen — Phase 4.5.1: Baseline P2 Full Validation Evaluation
Script: scripts/phase4/analysis/evaluate_baseline_p2_full_validation.py

Evaluates Baseline P2 (Direct-Regression U-Net) on all 100 validation input/reference pairs for:
  1. Best-validation checkpoint (75k microbatches / Step 9,375, Val Loss: 0.04334)
  2. Final checkpoint (100k microbatches / Step 12,500, Val Loss: 0.04515)

Protocol:
  - 100 validation samples (5 patients x 10 reference slices x 2 dose conditions)
  - Direct deterministic forward evaluation: restored = model.restore(n_t, d_t)
  - GPU inference timing per slice (with torch.cuda.synchronize())
  - Exact metric parity with NLM and Models A, B, C evaluations
  - Strict data isolation: ZERO test patient access
"""

import os
import sys
import time
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_contour_metrics
)

CKPT_P2_BEST = "checkpoints/phase4/baseline_p2/best_checkpoint.pt"          # 75k MB / step 9375
CKPT_P2_FINAL = "checkpoints/phase4/baseline_p2/checkpoint_step_12500.pt"   # 100k MB / step 12500

OUT_DIR = "logs/phase4/baseline_p2"
OUT_CSV_BEST = os.path.join(OUT_DIR, "full_validation_metrics_best_75k.csv")
OUT_CSV_FINAL = os.path.join(OUT_DIR, "full_validation_metrics_final_100k.csv")
OUT_SUMMARY_BEST = os.path.join(OUT_DIR, "full_validation_summary_best_75k.csv")
OUT_SUMMARY_FINAL = os.path.join(OUT_DIR, "full_validation_summary_final_100k.csv")


def evaluate_p2_checkpoint(ckpt_path, model_label, out_csv, out_summary_csv, val_ds, device):
    print(f"\n{'='*75}")
    print(f"Loading checkpoint: {ckpt_path}")
    print(f"Model Label: {model_label}")
    print(f"{'='*75}")

    model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n = len(val_ds)
    records = []
    total_infer_time = 0.0
    start_wall_time = time.time()

    # Warmup GPU
    with torch.no_grad():
        dummy_y = torch.zeros(1, 1, 512, 512, device=device)
        dummy_d = torch.tensor([0.10], device=device)
        _ = model.restore(dummy_y, dummy_d)
        if device.type == "cuda":
            torch.cuda.synchronize()

    for i in range(n):
        item = val_ds[i]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        d_frac = float(item["dose_fraction"].item())

        f_t = item["full"].unsqueeze(0).to(device)
        n_t = item["noisy"].unsqueeze(0).to(device)
        d_t = item["dose_fraction"].unsqueeze(0).to(device)

        # Precise GPU timing
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            restored = model.restore(n_t, d_t)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        slice_infer_time = t1 - t0
        total_infer_time += slice_infer_time

        f_np = f_t.squeeze().cpu().numpy()
        n_np = n_t.squeeze().cpu().numpy()
        p_np = restored.squeeze().cpu().numpy()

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

        # Fidelity metrics (PSNR and SSIM)
        fid = compute_fidelity_metrics(p_np, f_np, body_mask=body_mask)

        # HU Metrics
        diff = np.abs(p_hu - f_hu)
        sq_diff = (p_hu - f_hu) ** 2

        mae_global = float(np.mean(diff))
        rmse_global = float(np.sqrt(np.mean(sq_diff)))
        mae_body = float(np.mean(diff[body_mask])) if np.any(body_mask) else np.nan
        rmse_body = float(np.sqrt(np.mean(sq_diff[body_mask]))) if np.any(body_mask) else np.nan
        mae_low_density = float(np.mean(diff[low_mask])) if np.any(low_mask) else np.nan
        rmse_low_density = float(np.sqrt(np.mean(sq_diff[low_mask]))) if np.any(low_mask) else np.nan

        # Baseline input degraded metrics
        diff_n = np.abs(n_hu - f_hu)
        mae_body_degraded = float(np.mean(diff_n[body_mask])) if np.any(body_mask) else np.nan
        mae_low_degraded = float(np.mean(diff_n[low_mask])) if np.any(low_mask) else np.nan

        # Contour metric
        cnt = compute_contour_metrics(torch.from_numpy(p_np), torch.from_numpy(f_np))

        # Finite / NaN verification
        p_nans = int(np.isnan(p_np).sum())
        p_infs = int(np.isinf(p_np).sum())

        records.append({
            "model": model_label,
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
            "mae_low_density_hu": mae_low_density,
            "rmse_low_density_hu": rmse_low_density,
            "mae_body_hu_degraded": mae_body_degraded,
            "mae_low_density_hu_degraded": mae_low_degraded,
            "contour_mae": cnt["mae_gradient"],
            "inference_time_sec": slice_infer_time,
            "restored_nans": p_nans,
            "restored_infs": p_infs
        })

        if (i + 1) % 20 == 0 or (i + 1) == n:
            elapsed = time.time() - start_wall_time
            print(f"  [{i+1:3d}/{n}] {pid} {dose:14s} | "
                  f"Body PSNR: {fid['psnr_body_db']:.2f} dB | "
                  f"Body MAE: {mae_body:.1f} HU | "
                  f"Low-Density MAE: {mae_low_density:.1f} HU | "
                  f"Contour: {cnt['mae_gradient']:.4f} | "
                  f"Infer: {slice_infer_time*1000:.1f} ms | "
                  f"Elapsed: {elapsed:.1f}s")

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved per-slice results to: {out_csv}")

    # Summaries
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
        "low_density_pixel_pct_mean": grp["low_density_pixel_pct"].mean()
    })

    df_sum = pd.DataFrame(summaries)
    df_sum.to_csv(out_summary_csv, index=False)
    print(f"Saved summary breakdown to: {out_summary_csv}")

    return df


def print_cohort_metrics(df, label):
    print(f"\n{'='*75}")
    print(f"{label} — AGGREGATE COHORT SUMMARY (100 validation samples)")
    print(f"{'='*75}")
    cols = [
        "psnr_body_db", "ssim_body", "mae_body_hu", "rmse_body_hu",
        "mae_low_density_hu", "contour_mae", "psnr_global_db", "ssim_global"
    ]
    for c in cols:
        vals = df[c].dropna()
        print(f"  {c:28s}: {vals.mean():.4f} ± {vals.std():.4f}")

    print(f"  inference_time_sec          : {df['inference_time_sec'].mean():.4f} ± {df['inference_time_sec'].std():.4f} s ({df['inference_time_sec'].mean()*1000:.1f} ms)")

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
              f"Contour: {grp['contour_mae'].mean():.4f}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    print(f"Loaded Validation Dataset: {len(val_ds)} samples across 5 patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>)")

    # 1. Evaluate Baseline P2 Final (100k microbatches / Step 12,500)
    df_p2_final = evaluate_p2_checkpoint(
        ckpt_path=CKPT_P2_FINAL,
        model_label="Baseline P2 Final (100k)",
        out_csv=OUT_CSV_FINAL,
        out_summary_csv=OUT_SUMMARY_FINAL,
        val_ds=val_ds,
        device=device
    )
    print_cohort_metrics(df_p2_final, "Baseline P2 Final (100k / Step 12,500)")

    # 2. Evaluate Baseline P2 Best (75k microbatches / Step 9,375)
    df_p2_best = evaluate_p2_checkpoint(
        ckpt_path=CKPT_P2_BEST,
        model_label="Baseline P2 Best (75k)",
        out_csv=OUT_CSV_BEST,
        out_summary_csv=OUT_SUMMARY_BEST,
        val_ds=val_ds,
        device=device
    )
    print_cohort_metrics(df_p2_best, "Baseline P2 Best (75k / Step 9,375)")

    print("\nBaseline P2 Full Validation Evaluation Complete!")


if __name__ == "__main__":
    main()
