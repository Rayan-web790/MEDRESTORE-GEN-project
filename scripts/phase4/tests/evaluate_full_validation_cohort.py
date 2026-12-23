"""
MedRestore Gen — Phase 4.4.1C: Full Validation Cohort Evaluation
Script: scripts/phase4/tests/evaluate_full_validation_cohort.py

Executes complete validation cohort evaluation across:
  - 5 validation patients: <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>
  - 10 reference slices per patient (50 unique anatomical slices)
  - 2 simulated dose fractions: 0.10 (sim_dose_10pct) and 0.25 (sim_dose_25pct)
  - Total: 100 degraded/restored samples per evaluation condition

Evaluated Conditions:
  - Baseline: Degraded Low-Dose Input (100 samples)
  - Checkpoints:
      * 25k microbatches  (Step 3125)
      * 50k microbatches  (Step 6250)
      * 75k microbatches  (Step 9375)
      * 100k microbatches (Step 12500, Best Val Loss: 0.00792)
  - Sampling Modes (50 DDIM steps, eta=0):
      1. Original Unclipped DDIM
      2. Clipped x0 with Recomputed Consistent Epsilon (Song et al. ICLR 2021)

Metrics Reported Separately for:
  - Full Canvas: PSNR, SSIM, HU MAE, HU RMSE
  - Reference Body Mask (> -900 HU): PSNR, SSIM, HU MAE, HU RMSE, Contour MAE, False Contour Rate
  - Air / Background (<= -900 HU): PSNR, SSIM, HU MAE, HU RMSE, Contour MAE

Strict Governance:
  - ZERO test patient access
  - Zero modifications to model weights or historical logs
  - All metrics grouped by patient and dose condition (hierarchical statistics)
"""

import os
import sys
import time
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelA_ConditionalDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset
from scripts.phase4.models.losses import SobelOperators

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
CHECKPOINTS = {
    "25k_mb (Step 3125)":   "checkpoints/phase4/model_a/checkpoint_step_3125.pt",
    "50k_mb (Step 6250)":   "checkpoints/phase4/model_a/checkpoint_step_6250.pt",
    "75k_mb (Step 9375)":   "checkpoints/phase4/model_a/checkpoint_step_9375.pt",
    "100k_mb (Step 12500)": "checkpoints/phase4/model_a/checkpoint_step_12500.pt",
}

MODES = [
    ("unclipped",      "Original Unclipped DDIM"),
    ("clipped_recomp", "Clipped x0 (Recomputed Epsilon / Song et al.)"),
]

BATCH_SIZE   = 4
NUM_STEPS    = 50
BASE_SEED    = 42
HU_MIN       = -1000.0
HU_MAX       =  1500.0
BODY_HU_THR  = -900.0
EDGE_THR     = 0.15
EDGE_TOL_PX  = 2

OUT_CSV              = "logs/phase4/model_a/full_validation_metrics.csv"
OUT_PATIENT_SUMMARY  = "logs/phase4/model_a/full_validation_patient_summary.csv"
OUT_DOSE_SUMMARY     = "logs/phase4/model_a/full_validation_dose_summary.csv"
OUT_OVERALL_SUMMARY  = "logs/phase4/model_a/full_validation_overall_summary.csv"
VIZ_DIR              = "reports/phase4_model_development/visualizations/model_a"

# ─────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────────────────────
def norm_to_hu_np(arr):
    return ((arr + 1.0) / 2.0) * (HU_MAX - HU_MIN) + HU_MIN

def compute_slice_metrics(pred_norm, target_norm, sobel_op, device):
    """
    Computes distinct full-canvas, body-masked, and air-masked metrics.
    pred_norm, target_norm: numpy arrays (512, 512)
    """
    p = np.squeeze(pred_norm)
    t = np.squeeze(target_norm)

    p_hu = norm_to_hu_np(p)
    t_hu = norm_to_hu_np(t)

    # Reference-derived masks
    body_mask = t_hu > BODY_HU_THR
    air_mask  = ~body_mask

    # 1. Full Canvas Metrics
    psnr_canvas = float(skimage_psnr(t, p, data_range=2.0))
    ssim_canvas = float(skimage_ssim(t, p, data_range=2.0))
    diff = np.abs(p_hu - t_hu)
    mae_canvas = float(np.mean(diff))
    rmse_canvas = float(np.sqrt(np.mean((p_hu - t_hu)**2)))

    # 2. Body-Masked Metrics
    t_body = t.copy(); p_body = p.copy()
    t_body[~body_mask] = -1.0
    p_body[~body_mask] = -1.0
    psnr_body = float(skimage_psnr(t_body, p_body, data_range=2.0))
    ssim_body = float(skimage_ssim(t_body, p_body, data_range=2.0))
    mae_body  = float(np.mean(diff[body_mask])) if np.any(body_mask) else np.nan
    rmse_body = float(np.sqrt(np.mean((p_hu - t_hu)[body_mask]**2))) if np.any(body_mask) else np.nan

    # 3. Air-Masked Metrics
    t_air = t.copy(); p_air = p.copy()
    t_air[~air_mask] = -1.0
    p_air[~air_mask] = -1.0
    psnr_air = float(skimage_psnr(t_air, p_air, data_range=2.0))
    ssim_air = float(skimage_ssim(t_air, p_air, data_range=2.0))
    mae_air  = float(np.mean(diff[air_mask])) if np.any(air_mask) else np.nan
    rmse_air = float(np.sqrt(np.mean((p_hu - t_hu)[air_mask]**2))) if np.any(air_mask) else np.nan

    # 4. Contour & Gradient Errors
    with torch.no_grad():
        p_t = torch.from_numpy(p).unsqueeze(0).unsqueeze(0).float().to(device)
        t_t = torch.from_numpy(t).unsqueeze(0).unsqueeze(0).float().to(device)
        _, _, p_mag = sobel_op(p_t)
        _, _, t_mag = sobel_op(t_t)
        diff_mag = torch.abs(p_mag - t_mag).squeeze().cpu().numpy()

    mae_contour_body = float(np.mean(diff_mag[body_mask])) if np.any(body_mask) else np.nan
    mae_contour_air  = float(np.mean(diff_mag[air_mask])) if np.any(air_mask) else np.nan

    # 5. False Contour Rate
    p_edge = p_mag.squeeze().cpu().numpy() > EDGE_THR
    t_edge = t_mag.squeeze().cpu().numpy() > EDGE_THR
    if not np.any(p_edge):
        fcr = 0.0
    else:
        dist_true = distance_transform_edt(~t_edge)
        false_edges = p_edge & (dist_true > EDGE_TOL_PX)
        fcr = float(np.sum(false_edges) / np.sum(p_edge))

    return {
        "psnr_canvas_db":    psnr_canvas,
        "ssim_canvas":       ssim_canvas,
        "mae_canvas_hu":     mae_canvas,
        "rmse_canvas_hu":    rmse_canvas,
        "psnr_body_db":      psnr_body,
        "ssim_body":         ssim_body,
        "mae_body_hu":       mae_body,
        "rmse_body_hu":      rmse_body,
        "psnr_air_db":       psnr_air,
        "ssim_air":          ssim_air,
        "mae_air_hu":        mae_air,
        "rmse_air_hu":       rmse_air,
        "mae_contour_body":  mae_contour_body,
        "mae_contour_air":   mae_contour_air,
        "false_contour_rate": fcr
    }

@torch.no_grad()
def run_batched_ddim(model, y_batch, d_batch, mode, batch_indices, device, num_steps=NUM_STEPS):
    """
    Executes batched reverse DDIM.
    Each slice in the batch gets deterministic noise seeded by BASE_SEED + sample_index.
    """
    diffusion = model.diffusion
    b, _, h, w = y_batch.shape

    # Per-slice deterministic noise generation
    x_t_list = []
    for idx in batch_indices:
        torch.manual_seed(BASE_SEED + idx)
        x_t_list.append(torch.randn(1, 1, h, w, device=device))
    x_t = torch.cat(x_t_list, dim=0)

    times      = torch.linspace(0, diffusion.num_timesteps - 1, num_steps).long().to(device)
    times_prev = torch.cat([torch.tensor([-1], device=device), times[:-1]])

    for i in reversed(range(num_steps)):
        t_curr = torch.full((b,), times[i], device=device, dtype=torch.long)
        t_prev = times_prev[i].item()

        model_input = torch.cat([x_t, y_batch], dim=1)
        eps_pred    = model.unet(model_input, t_curr, d_batch)

        alpha_bar_curr = diffusion._extract(diffusion.alphas_cumprod, t_curr, x_t.shape)
        x_0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)

        if t_prev >= 0:
            t_prev_t = torch.full((b,), int(t_prev), device=device, dtype=torch.long)
            alpha_bar_prev = diffusion._extract(diffusion.alphas_cumprod, t_prev_t, x_t.shape)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar_curr)

        if mode == "unclipped":
            dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            x_t    = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt

        elif mode == "clipped_recomp":
            x_0_clip = torch.clamp(x_0_pred, -1.0, 1.0)
            eps_hat  = (x_t - torch.sqrt(alpha_bar_curr) * x_0_clip) / torch.sqrt(1.0 - alpha_bar_curr)
            dir_xt   = torch.sqrt(1.0 - alpha_bar_prev) * eps_hat
            x_t      = torch.sqrt(alpha_bar_prev) * x_0_clip + dir_xt
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return torch.clamp(x_t, -1.0, 1.0).cpu()

def save_example_visualization(f_np, n_np, p_np, save_path, title_str):
    f_img = norm_to_hu_np(f_np)
    n_img = norm_to_hu_np(n_np)
    p_img = norm_to_hu_np(p_np)
    err_img = np.abs(p_img - f_img)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    vmin, vmax = -1000.0, 1000.0

    axes[0].imshow(n_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Degraded Input")
    axes[0].axis("off")

    axes[1].imshow(p_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("Model A Restored")
    axes[1].axis("off")

    axes[2].imshow(f_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[2].set_title("Full-Dose Reference")
    axes[2].axis("off")

    im3 = axes[3].imshow(err_img, cmap="hot", vmin=0.0, vmax=250.0)
    axes[3].set_title("Absolute Error (HU)")
    axes[3].axis("off")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    plt.suptitle(title_str, fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Main Execution Loop
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 80, flush=True)
    print("MEDRESTORE GEN — PHASE 4.4.1C: FULL VALIDATION COHORT EVALUATION", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    sobel_op = SobelOperators().to(device)

    # 1. Load full validation dataset (100 samples)
    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=BASE_SEED)
    total_samples = len(val_ds)
    print(f"Validation cohort loaded: {total_samples} samples across 5 patients", flush=True)

    all_records = []
    t_global_start = time.time()

    # ── PART 1: DEGRADED INPUT BASELINE ───────────────────────────────────────
    print("\n" + "=" * 60, flush=True)
    print("EVALUATING DEGRADED INPUT BASELINE (100 samples)...", flush=True)
    print("=" * 60, flush=True)
    t0_base = time.time()
    for i in range(total_samples):
        item = val_ds[i]
        f_sl = item["full"].numpy()
        n_sl = item["noisy"].numpy()

        m = compute_slice_metrics(n_sl, f_sl, sobel_op, device)
        m.update({
            "sample_idx":     i,
            "patient_id":     item["patient_id"],
            "slice_index":    item["slice_index"],
            "dose_condition": item["dose_condition"],
            "dose_fraction":  item["dose_fraction"].item(),
            "checkpoint":     "Degraded Input Baseline",
            "mode_key":       "baseline",
            "mode_name":      "Degraded Input Baseline",
        })
        all_records.append(m)

    df_init = pd.DataFrame(all_records)
    df_init.to_csv(OUT_CSV, index=False)
    print(f"Baseline completed in {time.time()-t0_base:.1f}s. Body MAE: {df_init['mae_body_hu'].mean():.1f} HU | Body PSNR: {df_init['psnr_body_db'].mean():.2f} dB", flush=True)

    # ── PART 2: MODEL A CHECKPOINTS × SAMPLER MODES ───────────────────────────
    for ckpt_label, ckpt_path in CHECKPOINTS.items():
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] Checkpoint not found: {ckpt_path}", flush=True)
            continue

        print(f"\n{'='*70}", flush=True)
        print(f"LOADING CHECKPOINT: {ckpt_label} ({ckpt_path})", flush=True)
        print(f"{'='*70}", flush=True)

        ckpt = torch.load(ckpt_path, map_location=device)
        model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        for mode_key, mode_name in MODES:
            print(f"\n--- Running Mode: {mode_name} on {ckpt_label} ---", flush=True)
            t_mode_start = time.time()

            # Process in batches of 4
            num_batches = (total_samples + BATCH_SIZE - 1) // BATCH_SIZE
            for b_idx in range(num_batches):
                start_i = b_idx * BATCH_SIZE
                end_i   = min(start_i + BATCH_SIZE, total_samples)
                batch_indices = list(range(start_i, end_i))

                # Collate batch
                y_list = []
                d_list = []
                f_list = []
                metadata_list = []

                for s_i in batch_indices:
                    item = val_ds[s_i]
                    y_list.append(item["noisy"])
                    d_list.append(item["dose_fraction"])
                    f_list.append(item["full"].numpy())
                    metadata_list.append({
                        "sample_idx":     s_i,
                        "patient_id":     item["patient_id"],
                        "slice_index":    item["slice_index"],
                        "dose_condition": item["dose_condition"],
                        "dose_fraction":  item["dose_fraction"].item(),
                        "checkpoint":     ckpt_label,
                        "mode_key":       mode_key,
                        "mode_name":      mode_name,
                    })

                y_batch = torch.stack(y_list, dim=0).to(device)
                d_batch = torch.stack(d_list, dim=0).to(device)

                # Reverse DDIM
                t_b0 = time.time()
                restored_batch = run_batched_ddim(
                    model, y_batch, d_batch, mode=mode_key,
                    batch_indices=batch_indices, device=device
                )
                b_elapsed = time.time() - t_b0

                # Compute metrics per slice
                for local_i, meta in enumerate(metadata_list):
                    pred_np = restored_batch[local_i].numpy()
                    target_np = f_list[local_i]

                    m = compute_slice_metrics(pred_np, target_np, sobel_op, device)
                    m.update(meta)
                    all_records.append(m)

                if (b_idx + 1) % 5 == 0 or (b_idx + 1) == num_batches:
                    print(f"  [Batch {b_idx+1:2d}/{num_batches:2d}] Processed samples {start_i:2d}..{end_i-1:2d} ({b_elapsed:.2f}s, {b_elapsed/len(batch_indices):.2f}s/slice)", flush=True)

                # Periodic save
                pd.DataFrame(all_records).to_csv(OUT_CSV, index=False)

            mode_total_time = time.time() - t_mode_start
            print(f"--- Mode {mode_name} completed in {mode_total_time/60:.2f} minutes ---", flush=True)

        del model
        torch.cuda.empty_cache()

    # ── PART 3: AGGREGATE SUMMARIES ───────────────────────────────────────────
    print("\n" + "=" * 80, flush=True)
    print("COMPUTING HIERARCHICAL STATISTICAL SUMMARIES...", flush=True)
    print("=" * 80, flush=True)

    df = pd.DataFrame(all_records)
    df.to_csv(OUT_CSV, index=False)
    print(f"Full metrics saved to: {OUT_CSV} ({len(df)} records)", flush=True)

    metric_cols = [
        "psnr_canvas_db", "ssim_canvas", "mae_canvas_hu", "rmse_canvas_hu",
        "psnr_body_db", "ssim_body", "mae_body_hu", "rmse_body_hu",
        "psnr_air_db", "ssim_air", "mae_air_hu", "rmse_air_hu",
        "mae_contour_body", "mae_contour_air", "false_contour_rate"
    ]

    # 1. Overall Summary (Mean & Std)
    overall_mean = df.groupby(["checkpoint", "mode_name"])[metric_cols].mean()
    overall_std  = df.groupby(["checkpoint", "mode_name"])[metric_cols].std()
    overall_mean.columns = [f"{c}_mean" for c in overall_mean.columns]
    overall_std.columns  = [f"{c}_std" for c in overall_std.columns]
    overall_summary = pd.concat([overall_mean, overall_std], axis=1).reset_index()
    overall_summary.to_csv(OUT_OVERALL_SUMMARY, index=False)
    print(f"Overall summary saved to: {OUT_OVERALL_SUMMARY}", flush=True)

    # 2. Per-Patient Summary (hierarchical patient grouping)
    patient_summary = df.groupby(["checkpoint", "mode_name", "patient_id"])[metric_cols].mean().reset_index()
    patient_summary.to_csv(OUT_PATIENT_SUMMARY, index=False)
    print(f"Patient summary saved to: {OUT_PATIENT_SUMMARY}", flush=True)

    # 3. Per-Dose Summary
    dose_summary = df.groupby(["checkpoint", "mode_name", "dose_condition"])[metric_cols].mean().reset_index()
    dose_summary.to_csv(OUT_DOSE_SUMMARY, index=False)
    print(f"Dose summary saved to: {OUT_DOSE_SUMMARY}", flush=True)

    # ── PART 4: REPRESENTATIVE EXAMPLES ───────────────────────────────────────
    # Identify best and worst restoration slices under 75k unclipped (peak fidelity)
    df_75k = df[(df["checkpoint"].str.contains("75k")) & (df["mode_key"] == "unclipped")].copy()
    if not df_75k.empty:
        best_row = df_75k.loc[df_75k["mae_body_hu"].idxmin()]
        worst_row = df_75k.loc[df_75k["mae_body_hu"].idxmax()]

        print(f"\nBest restoration: Patient {best_row['patient_id']} Slice {best_row['slice_index']} ({best_row['dose_condition']}) | Body MAE: {best_row['mae_body_hu']:.1f} HU | PSNR: {best_row['psnr_body_db']:.2f} dB", flush=True)
        print(f"Worst restoration: Patient {worst_row['patient_id']} Slice {worst_row['slice_index']} ({worst_row['dose_condition']}) | Body MAE: {worst_row['mae_body_hu']:.1f} HU | PSNR: {worst_row['psnr_body_db']:.2f} dB", flush=True)

        # Generate figures
        ckpt = torch.load(CHECKPOINTS["75k_mb (Step 9375)"], map_location=device)
        model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        for case_label, row in [("best", best_row), ("worst", worst_row)]:
            item = val_ds[int(row["sample_idx"])]
            y_t = item["noisy"].unsqueeze(0).to(device)
            d_t = item["dose_fraction"].unsqueeze(0).to(device)
            f_np = item["full"].numpy()
            n_np = item["noisy"].numpy()

            torch.manual_seed(BASE_SEED + int(row["sample_idx"]))
            with torch.no_grad():
                res_t = run_batched_ddim(model, y_t, d_t, mode="unclipped", batch_indices=[int(row["sample_idx"])], device=device)
            p_np = res_t.squeeze().numpy()

            viz_path = os.path.join(VIZ_DIR, f"full_val_{case_label}_restoration.png")
            title = f"{case_label.upper()} RESTORATION: {row['patient_id']} (Slice {row['slice_index']}, {row['dose_condition']})\nBody PSNR: {row['psnr_body_db']:.2f} dB | Body MAE: {row['mae_body_hu']:.1f} HU | Contour MAE: {row['mae_contour_body']:.4f}"
            save_example_visualization(f_np, n_np, p_np, viz_path, title)
            print(f"Saved {case_label} visualization to: {viz_path}", flush=True)

        del model
        torch.cuda.empty_cache()

    total_el = time.time() - t_global_start
    print(f"\n{'='*80}", flush=True)
    print(f"FULL VALIDATION EVALUATION COMPLETED IN {total_el/60:.2f} MINUTES ({total_el:.1f}s)", flush=True)
    print(f"{'='*80}", flush=True)

if __name__ == "__main__":
    main()
