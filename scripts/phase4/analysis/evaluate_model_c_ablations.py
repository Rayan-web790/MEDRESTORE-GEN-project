"""
MedRestore Gen — Phase 4.6: Model C Contour-Weight Ablation Full Validation Evaluation Suite
Script: scripts/phase4/analysis/evaluate_model_c_ablations.py

Evaluates any or all Model C ablation variants on the 100 validation samples:
  - lambda_contour = 0.00 (checkpoints/phase4/model_c_lambda_0.00)
  - lambda_contour = 0.05 (checkpoints/phase4/model_c_lambda_0.05)
  - lambda_contour = 0.10 (checkpoints/phase4/model_c - nominal reference)
  - lambda_contour = 0.20 (checkpoints/phase4/model_c_lambda_0.20)

Protocol:
  - 100 validation samples (5 patients x 10 reference slices x 2 dose conditions)
  - Fixed deterministic DDIM 50-step inference (eta = 0.0, torch.manual_seed(42) reset per slice)
  - Exact metric parity with Model C nominal and baseline evaluations
  - Strict data isolation: ZERO test patient access (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>)
"""

import os
import sys
import time
import argparse
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_contour_metrics
)

ABLATION_SPECS = [
    {
        "lambda": 0.00,
        "tag": "model_c_lambda_0.00",
        "ckpt_dir": "checkpoints/phase4/model_c_lambda_0.00",
        "log_dir": "logs/phase4/model_c_lambda_0.00",
        "label": "Model C (lambda=0.00)"
    },
    {
        "lambda": 0.05,
        "tag": "model_c_lambda_0.05",
        "ckpt_dir": "checkpoints/phase4/model_c_lambda_0.05",
        "log_dir": "logs/phase4/model_c_lambda_0.05",
        "label": "Model C (lambda=0.05)"
    },
    {
        "lambda": 0.10,
        "tag": "model_c",
        "ckpt_dir": "checkpoints/phase4/model_c",
        "log_dir": "logs/phase4/model_c",
        "label": "Model C (lambda=0.10, Nominal)"
    },
    {
        "lambda": 0.20,
        "tag": "model_c_lambda_0.20",
        "ckpt_dir": "checkpoints/phase4/model_c_lambda_0.20",
        "log_dir": "logs/phase4/model_c_lambda_0.20",
        "label": "Model C (lambda=0.20)"
    }
]


def evaluate_checkpoint(ckpt_path, model_label, lambda_c, out_csv, out_summary_csv, val_ds, device):
    print(f"\n{'='*75}")
    print(f"Loading checkpoint: {ckpt_path}")
    print(f"Model: {model_label} (lambda_contour={lambda_c})")
    print(f"{'='*75}")

    model = ModelC_ContourResidualDDPM(lambda_contour=lambda_c).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n = len(val_ds)
    records = []
    start_wall_time = time.time()

    for i in range(n):
        item = val_ds[i]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        d_frac = float(item["dose_fraction"].item())

        f_t = item["full"].unsqueeze(0).to(device)
        n_t = item["noisy"].unsqueeze(0).to(device)
        d_t = item["dose_fraction"].unsqueeze(0).to(device)

        # Deterministic seed per slice
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            restored = model.restore(n_t, d_t, num_steps=50, use_ddim=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        slice_infer_time = t1 - t0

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
            "lambda_contour": lambda_c,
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
                  f"Infer: {slice_infer_time:.2f}s | "
                  f"Elapsed: {elapsed:.1f}s")

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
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
        "low_density_pixel_pct_mean": df["low_density_pixel_pct"].mean()
    })

    df_sum = pd.DataFrame(summaries)
    df_sum.to_csv(out_summary_csv, index=False)
    print(f"Saved summary breakdown to: {out_summary_csv}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Evaluate Model C Ablation Checkpoint(s)")
    parser.add_argument("--lambda_contour", type=float, default=None, help="Specific lambda to evaluate (0.00, 0.05, 0.10, 0.20)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Direct path to checkpoint")
    parser.add_argument("--model_label", type=str, default=None, help="Label for evaluated model")
    parser.add_argument("--check_only", action="store_true", help="Only check checkpoint presence without evaluating")
    args = parser.parse_args()

    print("=" * 80)
    print("MEDRESTORE GEN — PHASE 4.6: MODEL C ABLATION EVALUATION SUITE")
    print("=" * 80)

    # Check status of all 4 ablation checkpoints
    print("\nAblation Checkpoint Status on Disk:")
    for spec in ABLATION_SPECS:
        lc = spec["lambda"]
        d = spec["ckpt_dir"]
        ckpt_final = os.path.join(d, "checkpoint_step_12500.pt")
        ckpt_best = os.path.join(d, "best_checkpoint.pt")
        has_final = os.path.exists(ckpt_final)
        has_best = os.path.exists(ckpt_best)
        status_str = "READY (100k + Best present)" if (has_final and has_best) else "PENDING TRAINING"
        print(f"  lambda = {lc:.2f} ({spec['label']:<32}) | Dir: {d:<42} | Status: {status_str}")

    if args.check_only:
        print("\nStatic check complete. Exiting (--check_only was specified).")
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\nTarget Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    print(f"Loaded Validation Cohort: {len(val_ds)} samples across 5 patients")

    # If single checkpoint passed directly
    if args.checkpoint is not None:
        lc = args.lambda_contour if args.lambda_contour is not None else 0.10
        label = args.model_label or f"Model C (lambda={lc:.2f})"
        out_csv = f"logs/phase4/ablations/val_metrics_lambda_{lc:.2f}.csv"
        out_sum = f"logs/phase4/ablations/val_summary_lambda_{lc:.2f}.csv"
        evaluate_checkpoint(args.checkpoint, label, lc, out_csv, out_sum, val_ds, device)
        return

    # If specific lambda requested
    if args.lambda_contour is not None:
        target_spec = None
        for s in ABLATION_SPECS:
            if abs(s["lambda"] - args.lambda_contour) < 1e-4:
                target_spec = s
                break
        if target_spec is None:
            print(f"[ERROR] Unknown lambda: {args.lambda_contour}")
            return

        ckpt_final = os.path.join(target_spec["ckpt_dir"], "checkpoint_step_12500.pt")
        if not os.path.exists(ckpt_final):
            print(f"[BLOCKED] Checkpoint not found: {ckpt_final}")
            print(f"  Training for lambda={target_spec['lambda']} has not completed yet.")
            return

        out_csv = os.path.join(target_spec["log_dir"], "full_validation_metrics_final_100k.csv")
        out_sum = os.path.join(target_spec["log_dir"], "full_validation_summary_final_100k.csv")
        evaluate_checkpoint(ckpt_final, f"{target_spec['label']} Final (100k)", target_spec["lambda"], out_csv, out_sum, val_ds, device)
        return


if __name__ == "__main__":
    main()
