"""
MedRestore Gen — Phase 4.4.3: Full Validation Cohort Evaluation
Script: scripts/phase4/analysis/evaluate_model_b_full_validation.py

Evaluates ALL 100 validation slices with BOTH models (A and B).
Fixed deterministic DDIM 50-step inference.
Corrected metrics including true Low-Density MAE.
No test patient access.
"""

import os, sys, torch, numpy as np, pandas as pd
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelA_ConditionalDDPM, ModelB_ConditionalResidualDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import compute_fidelity_metrics, compute_hu_metrics, compute_contour_metrics

CKPT_B_BEST = "checkpoints/phase4/model_b/best_checkpoint.pt"  # 100k, same weights
CKPT_A_BEST = "checkpoints/phase4/model_a/best_checkpoint.pt"
OUT_CSV_B = "logs/phase4/model_b/full_validation_metrics.csv"
OUT_CSV_A = "logs/phase4/model_a/full_validation_metrics_rerun.csv"
OUT_SUM_B = "logs/phase4/model_b/full_validation_summary.csv"
OUT_SUM_COMPARE = "logs/phase4/model_b/model_a_vs_model_b_comparison.csv"

def evaluate_model(model, val_ds, device, model_label, out_csv):
    model.eval()
    records = []
    n = len(val_ds)
    print(f"\n{'='*70}")
    print(f"Evaluating {model_label} on {n} validation slices...")
    print(f"{'='*70}")

    for i in range(n):
        item = val_ds[i]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        f_t = item["full"].unsqueeze(0).to(device)
        n_t = item["noisy"].unsqueeze(0).to(device)
        d_t = item["dose_fraction"].unsqueeze(0).to(device)

        torch.manual_seed(42)
        with torch.no_grad():
            restored = model.restore(n_t, d_t, num_steps=50, use_ddim=True)

        f_np = f_t.squeeze().cpu().numpy()
        n_np = n_t.squeeze().cpu().numpy()
        p_np = restored.squeeze().cpu().numpy()

        f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
        n_hu = norm_to_hu(torch.from_numpy(n_np)).numpy()
        p_hu = norm_to_hu(torch.from_numpy(p_np)).numpy()

        body_mask = f_hu > -900.0
        low_mask  = ~body_mask

        # Fidelity metrics
        fid = compute_fidelity_metrics(p_np, f_np, body_mask=body_mask)

        # HU metrics — use direct array operations for correctness
        diff = np.abs(p_hu - f_hu)
        sq_diff = (p_hu - f_hu) ** 2

        mae_global  = float(np.mean(diff))
        rmse_global = float(np.sqrt(np.mean(sq_diff)))
        mae_body    = float(np.mean(diff[body_mask])) if np.any(body_mask) else np.nan
        rmse_body   = float(np.sqrt(np.mean(sq_diff[body_mask]))) if np.any(body_mask) else np.nan
        mae_low     = float(np.mean(diff[low_mask])) if np.any(low_mask) else np.nan
        rmse_low    = float(np.sqrt(np.mean(sq_diff[low_mask]))) if np.any(low_mask) else np.nan

        # Degraded input baseline metrics
        diff_n = np.abs(n_hu - f_hu)
        sq_diff_n = (n_hu - f_hu) ** 2
        mae_body_n  = float(np.mean(diff_n[body_mask])) if np.any(body_mask) else np.nan
        mae_low_n   = float(np.mean(diff_n[low_mask])) if np.any(low_mask) else np.nan

        # Contour
        cnt = compute_contour_metrics(torch.from_numpy(p_np), torch.from_numpy(f_np))

        # NaN check
        p_nans = int(np.isnan(p_np).sum())

        records.append({
            "model": model_label,
            "patient_id": pid,
            "dose_condition": dose,
            "slice_idx": i,
            "body_pixels": int(np.sum(body_mask)),
            "low_density_pixels": int(np.sum(low_mask)),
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
            "mae_body_hu_degraded": mae_body_n,
            "mae_low_density_hu_degraded": mae_low_n,
            "contour_mae": cnt["mae_gradient"],
            "restored_nans": p_nans
        })

        if (i+1) % 10 == 0 or (i+1) == n:
            print(f"  [{i+1:3d}/{n}] {pid} {dose} | Body PSNR: {fid['psnr_body_db']:.2f} dB | Body MAE: {mae_body:.1f} HU | Low-Density MAE: {mae_low:.1f} HU")

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved per-slice results: {out_csv}")
    return df

def print_summary(df, label):
    print(f"\n{'='*70}")
    print(f"{label} — AGGREGATE SUMMARY (Mean ± Std across {len(df)} slices)")
    print(f"{'='*70}")
    cols = ["psnr_body_db", "ssim_body", "mae_body_hu", "rmse_body_hu", "mae_low_density_hu", "contour_mae", "psnr_global_db", "ssim_global"]
    for c in cols:
        vals = df[c].dropna()
        print(f"  {c:30s}: {vals.mean():.4f} ± {vals.std():.4f}")

    print(f"\n  By Dose Condition:")
    for dose, grp in df.groupby("dose_condition"):
        print(f"  [{dose}] Body PSNR: {grp['psnr_body_db'].mean():.2f} dB | Body MAE: {grp['mae_body_hu'].mean():.1f} HU | Low-Density MAE: {grp['mae_low_density_hu'].mean():.1f} HU")

    print(f"\n  By Patient:")
    for pid, grp in df.groupby("patient_id"):
        print(f"  [{pid}] Body PSNR: {grp['psnr_body_db'].mean():.2f} dB | Body MAE: {grp['mae_body_hu'].mean():.1f} HU | Low-Density MAE: {grp['mae_low_density_hu'].mean():.1f} HU")

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    print(f"Validation dataset: {len(val_ds)} samples")

    # Evaluate Model B (best = 100k, bitwise identical weights to checkpoint_step_12500.pt)
    model_b = ModelB_ConditionalResidualDDPM().to(device)
    ckpt_b = torch.load(CKPT_B_BEST, map_location=device)
    model_b.load_state_dict(ckpt_b["model_state_dict"])
    df_b = evaluate_model(model_b, val_ds, device, "Model B (100k)", OUT_CSV_B)
    print_summary(df_b, "Model B (100k)")

    # Evaluate Model A (best checkpoint)
    model_a = ModelA_ConditionalDDPM().to(device)
    ckpt_a = torch.load(CKPT_A_BEST, map_location=device)
    model_a.load_state_dict(ckpt_a["model_state_dict"])
    df_a = evaluate_model(model_a, val_ds, device, "Model A (75k best)", OUT_CSV_A)
    print_summary(df_a, "Model A (75k best)")

    # Comparison summary
    summary_cols = ["psnr_body_db", "ssim_body", "mae_body_hu", "rmse_body_hu", "mae_low_density_hu", "contour_mae", "psnr_global_db", "ssim_global"]
    compare = []
    for c in summary_cols:
        compare.append({
            "metric": c,
            "model_a_mean": df_a[c].mean(),
            "model_a_std": df_a[c].std(),
            "model_b_mean": df_b[c].mean(),
            "model_b_std": df_b[c].std(),
            "delta_b_minus_a": df_b[c].mean() - df_a[c].mean()
        })
    df_compare = pd.DataFrame(compare)
    df_compare.to_csv(OUT_SUM_COMPARE, index=False)
    print(f"\nComparison saved: {OUT_SUM_COMPARE}")
    print("\n=== MODEL A vs MODEL B COMPARISON ===")
    print(df_compare.to_string(index=False))

    # Save Model B summary by dose and patient
    b_summary = []
    for dose, grp in df_b.groupby("dose_condition"):
        b_summary.append({"group": f"dose_{dose}", "psnr_body": grp["psnr_body_db"].mean(), "mae_body": grp["mae_body_hu"].mean(), "mae_low": grp["mae_low_density_hu"].mean(), "ssim_body": grp["ssim_body"].mean(), "contour_mae": grp["contour_mae"].mean()})
    for pid, grp in df_b.groupby("patient_id"):
        b_summary.append({"group": f"patient_{pid}", "psnr_body": grp["psnr_body_db"].mean(), "mae_body": grp["mae_body_hu"].mean(), "mae_low": grp["mae_low_density_hu"].mean(), "ssim_body": grp["ssim_body"].mean(), "contour_mae": grp["contour_mae"].mean()})
    pd.DataFrame(b_summary).to_csv(OUT_SUM_B, index=False)
    print(f"Model B breakdown saved: {OUT_SUM_B}")

if __name__ == "__main__":
    main()
