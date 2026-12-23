"""
MedRestore Gen — Phase 4.4.6: Model C Post-Training Full Validation Evaluation
Script: scripts/phase4/analysis/evaluate_model_c_full_validation.py

Evaluates Model C on all 100 validation input/reference pairs for:
  1. Best-validation checkpoint (90k microbatches / Step 11,250)
  2. Final checkpoint (100k microbatches / Step 12,500)

Protocol:
  - 100 validation samples (5 patients x 10 reference slices x 2 dose conditions)
  - Fixed deterministic DDIM 50-step inference (eta = 0, seed = 42 per slice)
  - Exact metric parity with Model A and Model B evaluations
  - Explicit low-density-region MAE naming and pixel percentage reporting
  - Strict data isolation: ZERO test patient access
"""

import os
import sys
import time
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_hu_metrics,
    compute_contour_metrics
)

CKPT_C_BEST = "checkpoints/phase4/model_c/best_checkpoint.pt"          # 90k MB / step 11250
CKPT_C_FINAL = "checkpoints/phase4/model_c/checkpoint_step_12500.pt"   # 100k MB / step 12500

OUT_CSV_BEST = "logs/phase4/model_c/full_validation_metrics_best_90k.csv"
OUT_CSV_FINAL = "logs/phase4/model_c/full_validation_metrics_final_100k.csv"
OUT_SUMMARY_BEST = "logs/phase4/model_c/full_validation_summary_best_90k.csv"
OUT_SUMMARY_FINAL = "logs/phase4/model_c/full_validation_summary_final_100k.csv"
OUT_UNIFIED_COMPARE = "logs/phase4/model_c/model_a_b_c_comparison.csv"


def evaluate_model_checkpoint(ckpt_path, model_label, out_csv, out_summary_csv, val_ds, device):
    print(f"\n{'='*75}")
    print(f"Loading checkpoint: {ckpt_path}")
    print(f"Model Label: {model_label}")
    print(f"{'='*75}")

    model = ModelC_ContourResidualDDPM(lambda_contour=0.10).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n = len(val_ds)
    records = []
    start_time = time.time()

    for i in range(n):
        item = val_ds[i]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        f_t = item["full"].unsqueeze(0).to(device)
        n_t = item["noisy"].unsqueeze(0).to(device)
        d_t = item["dose_fraction"].unsqueeze(0).to(device)

        # Deterministic per-slice seed
        torch.manual_seed(42)
        with torch.no_grad():
            restored = model.restore(n_t, d_t, num_steps=50, use_ddim=True)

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
        sq_diff_n = (n_hu - f_hu) ** 2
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
            "restored_nans": p_nans,
            "restored_infs": p_infs
        })

        if (i + 1) % 10 == 0 or (i + 1) == n:
            elapsed = time.time() - start_time
            print(f"  [{i+1:3d}/{n}] {pid} {dose:14s} | "
                  f"Body PSNR: {fid['psnr_body_db']:.2f} dB | "
                  f"Body MAE: {mae_body:.1f} HU | "
                  f"Low-Density MAE: {mae_low_density:.1f} HU | "
                  f"Contour MAE: {cnt['mae_gradient']:.4f} | "
                  f"Elapsed: {elapsed:.1f}s")

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved per-slice results to: {out_csv}")

    # Generate patient & dose level summary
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

    print("\n  By Dose Condition:")
    for dose, grp in df.groupby("dose_condition"):
        print(f"  [{dose:14s}] Body PSNR: {grp['psnr_body_db'].mean():.2f} dB | "
              f"Body MAE: {grp['mae_body_hu'].mean():.1f} HU | "
              f"Low-Density MAE: {grp['mae_low_density_hu'].mean():.1f} HU | "
              f"Contour MAE: {grp['contour_mae'].mean():.4f}")

    print("\n  By Patient:")
    for pid, grp in df.groupby("patient_id"):
        print(f"  [{pid}] Body PSNR: {grp['psnr_body_db'].mean():.2f} dB | "
              f"Body MAE: {grp['mae_body_hu'].mean():.1f} HU | "
              f"Low-Density MAE: {grp['mae_low_density_hu'].mean():.1f} HU | "
              f"Contour MAE: {grp['contour_mae'].mean():.4f}")


def build_unified_comparison(df_c_final, df_c_best):
    print(f"\n{'='*75}")
    print("Building Unified Model A / Model B / Model C Comparison...")
    print(f"{'='*75}")

    # Load existing Model A rerun and Model B full validation metrics
    path_a = "logs/phase4/model_a/full_validation_metrics_rerun.csv"
    path_b = "logs/phase4/model_b/full_validation_metrics.csv"

    df_a = pd.read_csv(path_a)
    df_b = pd.read_csv(path_b)

    metrics = [
        ("psnr_body_db", "Body PSNR (dB)"),
        ("ssim_body", "Body SSIM"),
        ("mae_body_hu", "Body MAE (HU)"),
        ("rmse_body_hu", "Body RMSE (HU)"),
        ("mae_low_density_hu", "Low-Density-Region MAE (HU)"),
        ("contour_mae", "Contour MAE"),
        ("psnr_global_db", "Global PSNR (dB)"),
        ("ssim_global", "Global SSIM")
    ]

    rows = []
    for col, name in metrics:
        a_m, a_s = df_a[col].mean(), df_a[col].std()
        b_m, b_s = df_b[col].mean(), df_b[col].std()
        cf_m, cf_s = df_c_final[col].mean(), df_c_final[col].std()
        cb_m, cb_s = df_c_best[col].mean(), df_c_best[col].std()

        # Primary equal budget comparison: Model C final (100k) vs Model B (100k) vs Model A (100k)
        delta_c100_vs_b100 = cf_m - b_m
        delta_c100_vs_a100 = cf_m - a_m

        rows.append({
            "metric_key": col,
            "metric_name": name,
            "model_a_100k_mean": a_m,
            "model_a_100k_std": a_s,
            "model_b_100k_mean": b_m,
            "model_b_100k_std": b_s,
            "model_c_100k_final_mean": cf_m,
            "model_c_100k_final_std": cf_s,
            "delta_c100_minus_b100": delta_c100_vs_b100,
            "delta_c100_minus_a100": delta_c100_vs_a100,
            "model_c_90k_best_mean": cb_m,
            "model_c_90k_best_std": cb_s,
            "delta_c90k_minus_c100k": cb_m - cf_m
        })

    df_cmp = pd.DataFrame(rows)
    df_cmp.to_csv(OUT_UNIFIED_COMPARE, index=False)
    print(f"Saved unified comparison CSV to: {OUT_UNIFIED_COMPARE}")

    print("\nPRIMARY EQUAL-BUDGET COMPARISON (100k vs 100k vs 100k):")
    print(f"{'Metric':<30} | {'Model A (100k)':<18} | {'Model B (100k)':<18} | {'Model C Final (100k)':<20} | {'Delta (C-B)':<12}")
    print("-" * 105)
    for r in rows:
        str_a = f"{r['model_a_100k_mean']:.3f} ± {r['model_a_100k_std']:.3f}"
        str_b = f"{r['model_b_100k_mean']:.3f} ± {r['model_b_100k_std']:.3f}"
        str_c = f"{r['model_c_100k_final_mean']:.3f} ± {r['model_c_100k_final_std']:.3f}"
        delta = f"{r['delta_c100_minus_b100']:+.3f}"
        print(f"{r['metric_name']:<30} | {str_a:<18} | {str_b:<18} | {str_c:<20} | {delta:<12}")

    print("\nSECONDARY RESULT: MODEL C 90k BEST-VALIDATION CHECKPOINT:")
    print(f"{'Metric':<30} | {'Model C Final (100k)':<20} | {'Model C Best (90k)':<20} | {'Delta (90k - 100k)':<14}")
    print("-" * 90)
    for r in rows:
        str_cf = f"{r['model_c_100k_final_mean']:.3f} ± {r['model_c_100k_final_std']:.3f}"
        str_cb = f"{r['model_c_90k_best_mean']:.3f} ± {r['model_c_90k_best_std']:.3f}"
        delta_cb = f"{r['delta_c90k_minus_c100k']:+.3f}"
        print(f"{r['metric_name']:<30} | {str_cf:<20} | {str_cb:<20} | {delta_cb:<14}")


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    print(f"Loaded Validation Dataset: {len(val_ds)} samples across 5 patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>)")

    # 1. Evaluate Model C Final (100k microbatches / Step 12,500)
    df_c_final = evaluate_model_checkpoint(
        ckpt_path=CKPT_C_FINAL,
        model_label="Model C Final (100k)",
        out_csv=OUT_CSV_FINAL,
        out_summary_csv=OUT_SUMMARY_FINAL,
        val_ds=val_ds,
        device=device
    )
    print_cohort_metrics(df_c_final, "Model C Final (100k / Step 12,500)")

    # 2. Evaluate Model C Best (90k microbatches / Step 11,250)
    df_c_best = evaluate_model_checkpoint(
        ckpt_path=CKPT_C_BEST,
        model_label="Model C Best (90k)",
        out_csv=OUT_CSV_BEST,
        out_summary_csv=OUT_SUMMARY_BEST,
        val_ds=val_ds,
        device=device
    )
    print_cohort_metrics(df_c_best, "Model C Best (90k / Step 11,250)")

    # 3. Build Unified Comparison (Model A 100k vs Model B 100k vs Model C 100k, plus Model C 90k)
    build_unified_comparison(df_c_final, df_c_best)
    print("\nFull validation evaluation complete!")


if __name__ == "__main__":
    main()
