"""
MedRestore Gen — Phase 4.4.1: Corrected DDIM & Metric Verification
Script: scripts/phase4/tests/evaluate_corrected_ddim.py

Performs controlled, read-only evaluation of 25k and 50k checkpoints under:
1. Original Unclipped DDIM
2. Clipped x0 with original epsilon (Method 1)
3. Clipped x0 with recomputed consistent epsilon (Method 2, Standard Song et al.)

Evaluates against Degraded Input Baseline with separate:
- Full-canvas PSNR / SSIM
- Body-masked PSNR / SSIM
- Body-masked HU MAE
- Air/background HU MAE
- Body-masked contour error
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelA_ConditionalDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.models.losses import SobelOperators

def norm_to_hu_np(norm_arr, hu_min=-1000.0, hu_max=1500.0):
    return ((norm_arr + 1.0) / 2.0) * (hu_max - hu_min) + hu_min

def compute_all_metrics(pred_norm, target_norm, sobel_op):
    """
    Computes distinct full-canvas and body-masked metrics.
    Body mask: target_hu > -900.0 HU (reference ground truth).
    Air mask: target_hu <= -900.0 HU.
    """
    p_norm = pred_norm.squeeze()
    t_norm = target_norm.squeeze()
    
    t_hu = norm_to_hu_np(t_norm)
    p_hu = norm_to_hu_np(p_norm)
    
    body_mask = (t_hu > -900.0)
    air_mask = ~body_mask
    
    # 1. Full Canvas PSNR & SSIM
    psnr_canvas = float(skimage_psnr(t_norm, p_norm, data_range=2.0))
    ssim_canvas = float(skimage_ssim(t_norm, p_norm, data_range=2.0))
    
    # 2. Body-Masked PSNR & SSIM
    t_body_norm = t_norm.copy()
    p_body_norm = p_norm.copy()
    t_body_norm[~body_mask] = -1.0
    p_body_norm[~body_mask] = -1.0
    psnr_body = float(skimage_psnr(t_body_norm, p_body_norm, data_range=2.0))
    ssim_body = float(skimage_ssim(t_body_norm, p_body_norm, data_range=2.0))
    
    # 3. HU Errors
    abs_diff = np.abs(p_hu - t_hu)
    mae_body = float(np.mean(abs_diff[body_mask])) if np.any(body_mask) else 0.0
    mae_air = float(np.mean(abs_diff[air_mask])) if np.any(air_mask) else 0.0
    
    # 4. Body Contour Error
    with torch.no_grad():
        p_t = torch.from_numpy(p_norm).unsqueeze(0).unsqueeze(0).float()
        t_t = torch.from_numpy(t_norm).unsqueeze(0).unsqueeze(0).float()
        _, _, p_mag = sobel_op(p_t)
        _, _, t_mag = sobel_op(t_t)
        diff_mag = torch.abs(p_mag - t_mag).squeeze().numpy()
        mae_contour_body = float(np.mean(diff_mag[body_mask])) if np.any(body_mask) else 0.0
        
    return {
        "psnr_canvas_db": psnr_canvas,
        "ssim_canvas": ssim_canvas,
        "psnr_body_db": psnr_body,
        "ssim_body": ssim_body,
        "mae_body_hu": mae_body,
        "mae_air_hu": mae_air,
        "mae_contour_body": mae_contour_body
    }

@torch.no_grad()
def run_ddim_sampler(model, y, d, mode="unclipped", num_steps=50, seed=42):
    """
    Executes reverse DDIM sampling under mode:
    - 'unclipped': Original implementation (no x0 clipping during trajectory)
    - 'clipped_raw_eps': Clipped x0 with original predicted epsilon (Method 1)
    - 'clipped_recomputed_eps': Clipped x0 with recomputed consistent epsilon (Method 2, Song et al.)
    """
    diffusion = model.diffusion
    b, _, h, w = y.shape
    device = y.device
    
    torch.manual_seed(seed)
    x_t = torch.randn(b, 1, h, w, device=device)
    
    times = torch.linspace(0, diffusion.num_timesteps - 1, num_steps).long().to(device)
    times_prev = torch.cat([torch.tensor([-1], device=device), times[:-1]])
    
    for i in reversed(range(num_steps)):
        t_curr = torch.full((b,), times[i], device=device, dtype=torch.long)
        t_prev = times_prev[i]
        
        model_input = torch.cat([x_t, y], dim=1)
        eps_pred = model.unet(model_input, t_curr, d)
        
        alpha_bar_curr = diffusion._extract(diffusion.alphas_cumprod, t_curr, x_t.shape)
        x_0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)
        
        if t_prev >= 0:
            t_prev_tensor = torch.full((b,), t_prev, device=device, dtype=torch.long)
            alpha_bar_prev = diffusion._extract(diffusion.alphas_cumprod, t_prev_tensor, x_t.shape)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar_curr)
            
        if mode == "unclipped":
            dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            x_t = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt
            
        elif mode == "clipped_raw_eps":
            x_0_clip = torch.clamp(x_0_pred, -1.0, 1.0)
            dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            x_t = torch.sqrt(alpha_bar_prev) * x_0_clip + dir_xt
            
        elif mode == "clipped_recomputed_eps":
            x_0_clip = torch.clamp(x_0_pred, -1.0, 1.0)
            # Recomputed epsilon: eps_hat = (x_t - sqrt(alpha_bar_curr) * x_0_clip) / sqrt(1 - alpha_bar_curr)
            eps_recomputed = (x_t - torch.sqrt(alpha_bar_curr) * x_0_clip) / torch.sqrt(1.0 - alpha_bar_curr)
            dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_recomputed
            x_t = torch.sqrt(alpha_bar_prev) * x_0_clip + dir_xt
            
        else:
            raise ValueError(f"Unknown mode: {mode}")
            
    return torch.clamp(x_t, -1.0, 1.0)

def main():
    print("=" * 80)
    print("MEDRESTORE GEN — PHASE 4.4.1: CORRECTED DDIM & METRIC VERIFICATION")
    print("=" * 80)
    
    torch.set_num_threads(4)
    device = torch.device("cpu") # Isolated CPU evaluation to protect running training task
    sobel_op = SobelOperators().to(device)
    
    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    # Representative cohort: 5 patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>)
    rep_indices = [0, 20, 40, 60, 80]
    
    checkpoints = {
        "50k_mb (Step 6250)": "checkpoints/phase4/model_a/checkpoint_step_6250.pt",
        "25k_mb (Step 3125)": "checkpoints/phase4/model_a/checkpoint_step_3125.pt"
    }
    
    modes = [
        ("unclipped", "Original Unclipped DDIM"),
        ("clipped_raw_eps", "Clipped x0 (Raw Epsilon)"),
        ("clipped_recomputed_eps", "Clipped x0 (Recomputed Epsilon / Song et al.)")
    ]
    
    all_results = []
    
    # 1. Baseline Degraded Input Evaluation
    print("\nEvaluating Degraded Input Baseline across 5 representative validation slices...")
    for idx in rep_indices:
        item = val_ds[idx]
        f_sl = item["full"].numpy()
        n_sl = item["noisy"].numpy()
        m = compute_all_metrics(n_sl, f_sl, sobel_op)
        m.update({
            "model": "Degraded Input Baseline",
            "checkpoint": "N/A",
            "mode": "N/A",
            "patient_id": item["patient_id"],
            "dose_condition": item["dose_condition"]
        })
        all_results.append(m)
        
    df_deg = pd.DataFrame([r for r in all_results if r["model"] == "Degraded Input Baseline"])
    print(f"Degraded Input Summary:")
    print(f"  PSNR Canvas: {df_deg['psnr_canvas_db'].mean():.2f} dB | PSNR Body: {df_deg['psnr_body_db'].mean():.2f} dB")
    print(f"  SSIM Canvas: {df_deg['ssim_canvas'].mean():.3f} | SSIM Body: {df_deg['ssim_body'].mean():.3f}")
    print(f"  Body MAE: {df_deg['mae_body_hu'].mean():.1f} HU | Air MAE: {df_deg['mae_air_hu'].mean():.1f} HU | Contour Body: {df_deg['mae_contour_body'].mean():.4f}")
    
    # 2. Checkpoints & Sampler Configurations
    for ckpt_label, ckpt_path in checkpoints.items():
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}, skipping.")
            continue
            
        print(f"\n--- Loading Checkpoint: {ckpt_label} ({ckpt_path}) ---")
        ckpt = torch.load(ckpt_path, map_location=device)
        model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        
        for mode_key, mode_name in modes:
            print(f"Running mode: {mode_name}...")
            for idx in rep_indices:
                item = val_ds[idx]
                f_sl = item["full"].unsqueeze(0)
                n_sl = item["noisy"].unsqueeze(0)
                d_frac = item["dose_fraction"].unsqueeze(0)
                
                restored = run_ddim_sampler(model, n_sl, d_frac, mode=mode_key, num_steps=50, seed=42)
                
                m = compute_all_metrics(restored.numpy(), f_sl.numpy(), sobel_op)
                m.update({
                    "model": "Model A",
                    "checkpoint": ckpt_label,
                    "mode": mode_name,
                    "patient_id": item["patient_id"],
                    "dose_condition": item["dose_condition"]
                })
                all_results.append(m)
                
    df_all = pd.DataFrame(all_results)
    csv_out = "logs/phase4/model_a/corrected_ddim_verification_metrics.csv"
    df_all.to_csv(csv_out, index=False)
    print(f"\nSaved detailed metrics to: {csv_out}")
    
    # Aggregate Summary
    summary = df_all.groupby(["model", "checkpoint", "mode"])[
        ["psnr_canvas_db", "psnr_body_db", "ssim_canvas", "ssim_body", "mae_body_hu", "mae_air_hu", "mae_contour_body"]
    ].mean().reset_index()
    
    print("\n" + "=" * 80)
    print("AGGREGATE VERIFICATION SUMMARY")
    print("=" * 80)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
