"""
MedRestore Gen — Phase 4.4.1 Finalization: Comprehensive Corrected DDIM Evaluation
Script: scripts/phase4/tests/evaluate_all_checkpoints.py

GPU-accelerated evaluation of all 4 Model A milestone checkpoints (25k, 50k, 75k, 100k)
under 3 DDIM sampler configurations:
  1. unclipped       — Original implementation (no x0 clamping)
  2. clipped_raw_eps — Clipped x0 with original predicted epsilon (Method 1)
  3. clipped_recomp  — Clipped x0 with recomputed consistent epsilon (Song et al. / Method 2)

Evaluation on 5 representative validation slices (identical across all conditions):
  Patients: <LOCAL_PATIENT_ID> (idx 0), <LOCAL_PATIENT_ID> (idx 20), <LOCAL_PATIENT_ID> (idx 40), <LOCAL_PATIENT_ID> (idx 60), <LOCAL_PATIENT_ID> (idx 80)
  All are sim_dose_10pct (dose_fraction=0.10)

Metrics reported per slice and aggregated:
  - Full-canvas PSNR & SSIM
  - Reference-derived body-mask PSNR & SSIM  (body_mask: target_hu > -900 HU)
  - Body HU MAE & RMSE
  - Air/background HU MAE   (air_mask: target_hu <= -900 HU)
  - Body contour/gradient MAE
  - False contour rate

Also reports Degraded Input Baseline for reference.
Does NOT access test patients. Does NOT modify model weights or checkpoints.
"""

import os
import sys
import time
import torch
import numpy as np
import pandas as pd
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
    "25k_mb (Step 3125)":  "checkpoints/phase4/model_a/checkpoint_step_3125.pt",
    "50k_mb (Step 6250)":  "checkpoints/phase4/model_a/checkpoint_step_6250.pt",
    "75k_mb (Step 9375)":  "checkpoints/phase4/model_a/checkpoint_step_9375.pt",
    "100k_mb (Step 12500)": "checkpoints/phase4/model_a/checkpoint_step_12500.pt",
}

MODES = [
    ("unclipped",      "Original Unclipped DDIM"),
    ("clipped_raw_eps","Clipped x0 (Raw Epsilon / Method 1)"),
    ("clipped_recomp", "Clipped x0 (Recomputed Epsilon / Song et al. Method 2)"),
]

REP_INDICES  = [0, 20, 40, 60, 80]   # <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> — all sim_dose_10pct
NUM_STEPS    = 50
SEED         = 42
HU_MIN       = -1000.0
HU_MAX       =  1500.0
BODY_HU_THR  = -900.0
EDGE_THR     = 0.15
EDGE_TOL_PX  = 2

OUT_CSV      = "logs/phase4/model_a/corrected_ddim_verification_metrics.csv"
OUT_SUMMARY  = "logs/phase4/model_a/corrected_ddim_verification_summary.csv"

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def norm_to_hu_np(arr):
    return ((arr + 1.0) / 2.0) * (HU_MAX - HU_MIN) + HU_MIN

def compute_all_metrics(pred_norm, target_norm, sobel_op, device):
    """
    pred_norm, target_norm: numpy arrays, shape (512,512) or (1,512,512).
    Returns dict of all metrics.
    """
    p = np.squeeze(pred_norm)
    t = np.squeeze(target_norm)

    p_hu = norm_to_hu_np(p)
    t_hu = norm_to_hu_np(t)

    # Masks derived from REFERENCE only
    body_mask = t_hu > BODY_HU_THR
    air_mask  = ~body_mask

    # 1. Full-canvas PSNR & SSIM
    psnr_canvas = float(skimage_psnr(t, p, data_range=2.0))
    ssim_canvas = float(skimage_ssim(t, p, data_range=2.0))

    # 2. Body-masked PSNR & SSIM (non-body pixels zeroed to background value)
    t_body = t.copy(); p_body = p.copy()
    t_body[~body_mask] = -1.0
    p_body[~body_mask] = -1.0
    psnr_body = float(skimage_psnr(t_body, p_body, data_range=2.0))
    ssim_body = float(skimage_ssim(t_body, p_body, data_range=2.0))

    # 3. HU errors
    abs_diff = np.abs(p_hu - t_hu)
    mae_body    = float(np.mean(abs_diff[body_mask])) if np.any(body_mask) else np.nan
    rmse_body   = float(np.sqrt(np.mean((p_hu - t_hu)[body_mask]**2))) if np.any(body_mask) else np.nan
    mae_air     = float(np.mean(abs_diff[air_mask]))  if np.any(air_mask)  else np.nan
    mae_global  = float(np.mean(abs_diff))
    rmse_global = float(np.sqrt(np.mean((p_hu - t_hu)**2)))

    # 4. Body contour / gradient error  (Sobel on normalized arrays)
    with torch.no_grad():
        p_t = torch.from_numpy(p).unsqueeze(0).unsqueeze(0).float().to(device)
        t_t = torch.from_numpy(t).unsqueeze(0).unsqueeze(0).float().to(device)
        _, _, p_mag = sobel_op(p_t)
        _, _, t_mag = sobel_op(t_t)
        diff_mag = torch.abs(p_mag - t_mag).squeeze().cpu().numpy()

    # Contour MAE over body region
    mae_contour_body = float(np.mean(diff_mag[body_mask])) if np.any(body_mask) else np.nan

    # 5. False contour rate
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
        "psnr_body_db":      psnr_body,
        "ssim_body":         ssim_body,
        "mae_body_hu":       mae_body,
        "rmse_body_hu":      rmse_body,
        "mae_air_hu":        mae_air,
        "mae_global_hu":     mae_global,
        "rmse_global_hu":    rmse_global,
        "mae_contour_body":  mae_contour_body,
        "false_contour_rate": fcr,
    }


@torch.no_grad()
def run_ddim(model, y, d, mode, device, num_steps=NUM_STEPS, seed=SEED):
    """
    Runs reverse DDIM with one of three x0-handling strategies.
    y, d are (1,1,H,W) and (1,) tensors on `device`.
    Returns restored (1,1,H,W) tensor on CPU.
    """
    diffusion = model.diffusion
    b, _, h, w = y.shape

    torch.manual_seed(seed)
    x_t = torch.randn(b, 1, h, w, device=device)

    # Identical timestep sequence across all modes
    times      = torch.linspace(0, diffusion.num_timesteps - 1, num_steps).long().to(device)
    times_prev = torch.cat([torch.tensor([-1], device=device), times[:-1]])

    for i in reversed(range(num_steps)):
        t_curr = torch.full((b,), times[i], device=device, dtype=torch.long)
        t_prev = times_prev[i].item()

        model_input = torch.cat([x_t, y], dim=1)
        eps_pred    = model.unet(model_input, t_curr, d)

        alpha_bar_curr = diffusion._extract(diffusion.alphas_cumprod, t_curr, x_t.shape)
        x_0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)

        if t_prev >= 0:
            t_prev_t  = torch.full((b,), int(t_prev), device=device, dtype=torch.long)
            alpha_bar_prev = diffusion._extract(diffusion.alphas_cumprod, t_prev_t, x_t.shape)
        else:
            # Final step: alpha_bar_prev = 1  →  x_t = x_0_pred (pure denoised)
            alpha_bar_prev = torch.ones_like(alpha_bar_curr)

        if mode == "unclipped":
            dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            x_t    = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt

        elif mode == "clipped_raw_eps":
            x_0_clip = torch.clamp(x_0_pred, -1.0, 1.0)
            dir_xt   = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            x_t      = torch.sqrt(alpha_bar_prev) * x_0_clip + dir_xt

        elif mode == "clipped_recomp":
            x_0_clip = torch.clamp(x_0_pred, -1.0, 1.0)
            # Recompute epsilon consistently from clamped x_0:
            #   eps_hat = (x_t - sqrt(alpha_bar_curr) * x_0_clip) / sqrt(1 - alpha_bar_curr)
            eps_hat  = (x_t - torch.sqrt(alpha_bar_curr) * x_0_clip) / \
                       torch.sqrt(1.0 - alpha_bar_curr)
            dir_xt   = torch.sqrt(1.0 - alpha_bar_prev) * eps_hat
            x_t      = torch.sqrt(alpha_bar_prev) * x_0_clip + dir_xt
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return torch.clamp(x_t, -1.0, 1.0).cpu()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 80)
    print("MEDRESTORE GEN — PHASE 4.4.1 FINALIZATION: CORRECTED DDIM EVALUATION")
    print("=" * 80)

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" +
          (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"Checkpoints: {list(CHECKPOINTS.keys())}")
    print(f"Modes:       {[m[1] for m in MODES]}")
    print(f"Val indices: {REP_INDICES}  (seed={SEED})")
    print(f"DDIM steps:  {NUM_STEPS}  eta=0 (deterministic)")
    print(f"HU range:    [{HU_MIN:.0f}, {HU_MAX:.0f}]  (body threshold: {BODY_HU_THR:.0f})")
    print()

    sobel_op = SobelOperators().to(device)

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=SEED)
    print(f"Validation dataset: {len(val_ds)} samples  (5 patients x 20 slices x 1 dose cond)")

    all_results = []
    t_global = time.time()

    # ── 1. Degraded Input Baseline ────────────────────────────────────────────
    print("\n--- DEGRADED INPUT BASELINE ---")
    for idx in REP_INDICES:
        item = val_ds[idx]
        f_np = item["full"].numpy()
        n_np = item["noisy"].numpy()
        m = compute_all_metrics(n_np, f_np, sobel_op, device)
        m.update({
            "checkpoint": "Degraded Input Baseline",
            "mode_key":   "baseline",
            "mode_name":  "Degraded Input Baseline",
            "patient_id": item["patient_id"],
            "dose_condition": item["dose_condition"],
            "val_idx":    idx,
            "elapsed_s":  round(time.time() - t_global, 2),
        })
        all_results.append(m)
        print(f"  [{item['patient_id']}] PSNR canvas: {m['psnr_canvas_db']:.2f} dB | "
              f"PSNR body: {m['psnr_body_db']:.2f} dB | "
              f"Body MAE: {m['mae_body_hu']:.1f} HU | "
              f"Air MAE: {m['mae_air_hu']:.1f} HU")

    # ── 2. Model A checkpoints × sampler modes ───────────────────────────────
    for ckpt_label, ckpt_path in CHECKPOINTS.items():
        if not os.path.exists(ckpt_path):
            print(f"\n[SKIP] Checkpoint not found: {ckpt_path}")
            continue

        print(f"\n{'='*70}")
        print(f"Loading checkpoint: {ckpt_label}  ({ckpt_path})")
        t_load = time.time()
        ckpt  = torch.load(ckpt_path, map_location=device)
        model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        print(f"  Loaded in {time.time()-t_load:.1f}s  |  "
              f"stored val_loss={ckpt.get('val_loss', 'N/A'):.5f}  "
              f"opt_step={ckpt.get('opt_step', 'N/A')}")

        for mode_key, mode_name in MODES:
            print(f"\n  Mode: {mode_name}")
            t_mode = time.time()
            for idx in REP_INDICES:
                item  = val_ds[idx]
                f_sl  = item["full"].unsqueeze(0).to(device)   # (1,1,H,W)
                n_sl  = item["noisy"].unsqueeze(0).to(device)
                d_frac = item["dose_fraction"].unsqueeze(0).to(device)

                t0 = time.time()
                restored = run_ddim(model, n_sl, d_frac, mode=mode_key, device=device)
                elapsed_s = time.time() - t0

                m = compute_all_metrics(
                    restored.numpy(),
                    f_sl.cpu().numpy(),
                    sobel_op, device
                )
                m.update({
                    "checkpoint":    ckpt_label,
                    "mode_key":      mode_key,
                    "mode_name":     mode_name,
                    "patient_id":    item["patient_id"],
                    "dose_condition":item["dose_condition"],
                    "val_idx":       idx,
                    "elapsed_s":     round(elapsed_s, 2),
                })
                all_results.append(m)
                print(f"    [{item['patient_id']}] PSNR canvas: {m['psnr_canvas_db']:.2f} dB | "
                      f"PSNR body: {m['psnr_body_db']:.2f} dB | "
                      f"Body MAE: {m['mae_body_hu']:.1f} HU | "
                      f"Air MAE: {m['mae_air_hu']:.1f} HU | "
                      f"FCR: {m['false_contour_rate']:.3f}  ({elapsed_s:.1f}s)")

            # Partial save after each mode (in case of interruption)
            pd.DataFrame(all_results).to_csv(OUT_CSV, index=False)
            print(f"  Mode elapsed: {time.time()-t_mode:.1f}s")

        del model; torch.cuda.empty_cache()

    # ── 3. Aggregate summary ─────────────────────────────────────────────────
    df = pd.DataFrame(all_results)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nFull per-slice results saved: {OUT_CSV}")

    agg_cols = ["psnr_canvas_db", "ssim_canvas", "psnr_body_db", "ssim_body",
                "mae_body_hu", "rmse_body_hu", "mae_air_hu", "mae_global_hu",
                "rmse_global_hu", "mae_contour_body", "false_contour_rate"]

    summary = (df.groupby(["checkpoint", "mode_name"])[agg_cols]
                 .mean()
                 .reset_index())
    summary.to_csv(OUT_SUMMARY, index=False)

    print("\n" + "="*80)
    print("AGGREGATE SUMMARY (mean over 5 validation slices)")
    print("="*80)
    with pd.option_context("display.max_columns", None, "display.width", 200,
                            "display.float_format", "{:.4f}".format):
        print(summary.to_string(index=False))

    print(f"\nTotal evaluation time: {time.time()-t_global:.1f}s")
    print(f"Summary saved: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
