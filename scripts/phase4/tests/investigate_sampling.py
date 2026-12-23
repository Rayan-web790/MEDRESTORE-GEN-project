import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelA_ConditionalDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import compute_fidelity_metrics, compute_hu_metrics, norm_to_hu_np

def run_investigation():
    ckpt_path = "checkpoints/phase4/model_a/checkpoint_step_6250.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Checkpoint microbatch: {ckpt['microbatch']}, opt_step: {ckpt['opt_step']}, val_loss: {ckpt['val_loss']:.5f}")

    model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    item = val_ds[0]
    full_sl = item["full"].unsqueeze(0)
    noisy_sl = item["noisy"].unsqueeze(0)
    d_frac = item["dose_fraction"].unsqueeze(0)
    pat_id = item["patient_id"]
    dose_cond = item["dose_condition"]

    print(f"Sample: Patient {pat_id}, Dose {dose_cond}")
    print(f"Full range: [{full_sl.min():.3f}, {full_sl.max():.3f}], mean: {full_sl.mean():.3f}")
    print(f"Noisy range: [{noisy_sl.min():.3f}, {noisy_sl.max():.3f}], mean: {noisy_sl.mean():.3f}")

    diffusion = model.diffusion
    num_steps = 50
    times = torch.linspace(0, 999, num_steps).long()
    times_prev = torch.cat([torch.tensor([-1]), times[:-1]])

    # 1. CURRENT UNCLIPPED SAMPLING
    torch.manual_seed(42)
    x_t = torch.randn(1, 1, 512, 512)
    
    print("\n--- TRACING CURRENT UNCLIPPED DDIM ---")
    for i in reversed(range(num_steps)):
        t_curr = torch.full((1,), times[i], dtype=torch.long)
        t_prev = times_prev[i]
        model_input = torch.cat([x_t, noisy_sl], dim=1)
        with torch.no_grad():
            eps_pred = model.unet(model_input, t_curr, d_frac)
        
        alpha_bar_curr = diffusion._extract(diffusion.alphas_cumprod, t_curr, x_t.shape)
        x_0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)
        
        if i in [49, 45, 40, 30, 20, 10, 0]:
            print(f"Step {i:2d} (t={times[i].item():3d}): eps=[{eps_pred.min():.2f}, {eps_pred.max():.2f}], x0_pred=[{x_0_pred.min():.2f}, {x_0_pred.max():.2f}], xt=[{x_t.min():.2f}, {x_t.max():.2f}]")
        
        if t_prev >= 0:
            t_prev_tensor = torch.full((1,), t_prev, dtype=torch.long)
            alpha_bar_prev = diffusion._extract(diffusion.alphas_cumprod, t_prev_tensor, x_t.shape)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar_curr)
            
        dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
        x_t = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt

    unclipped_pred = torch.clamp(x_t, -1.0, 1.0)
    
    # 2. STANDARD CLIPPED DDIM (x_0 clamped to [-1, 1] at each step)
    torch.manual_seed(42)
    x_t_clip = torch.randn(1, 1, 512, 512)
    print("\n--- TRACING CLIPPED DDIM (x0 clamped to [-1, 1]) ---")
    for i in reversed(range(num_steps)):
        t_curr = torch.full((1,), times[i], dtype=torch.long)
        t_prev = times_prev[i]
        model_input = torch.cat([x_t_clip, noisy_sl], dim=1)
        with torch.no_grad():
            eps_pred = model.unet(model_input, t_curr, d_frac)
        
        alpha_bar_curr = diffusion._extract(diffusion.alphas_cumprod, t_curr, x_t_clip.shape)
        x_0_pred = (x_t_clip - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)
        x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0) # Standard DDIM clipping
        
        if i in [49, 45, 40, 30, 20, 10, 0]:
            print(f"Step {i:2d} (t={times[i].item():3d}): eps=[{eps_pred.min():.2f}, {eps_pred.max():.2f}], x0_pred=[{x_0_pred.min():.2f}, {x_0_pred.max():.2f}], xt=[{x_t_clip.min():.2f}, {x_t_clip.max():.2f}]")
        
        if t_prev >= 0:
            t_prev_tensor = torch.full((1,), t_prev, dtype=torch.long)
            alpha_bar_prev = diffusion._extract(diffusion.alphas_cumprod, t_prev_tensor, x_t_clip.shape)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar_curr)
            
        dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
        x_t_clip = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt

    clipped_pred = torch.clamp(x_t_clip, -1.0, 1.0)

    # 3. METRIC COMPARISON
    f_np = full_sl.squeeze().numpy()
    n_np = noisy_sl.squeeze().numpy()
    u_np = unclipped_pred.squeeze().numpy()
    c_np = clipped_pred.squeeze().numpy()

    print("\n--- METRIC COMPARISONS ON PATIENT <LOCAL_PATIENT_ID> ---")
    fid_deg = compute_fidelity_metrics(n_np, f_np)
    hu_deg = compute_hu_metrics(norm_to_hu_np(n_np), norm_to_hu_np(f_np))
    print(f"Degraded Input (Baseline): PSNR = {fid_deg['psnr_body_db']:.2f} dB, Body MAE = {hu_deg['mae_body_hu']:.1f} HU")

    fid_u = compute_fidelity_metrics(u_np, f_np)
    hu_u = compute_hu_metrics(norm_to_hu_np(u_np), norm_to_hu_np(f_np))
    print(f"Model A (Current Unclipped): PSNR = {fid_u['psnr_body_db']:.2f} dB, Body MAE = {hu_u['mae_body_hu']:.1f} HU")

    fid_c = compute_fidelity_metrics(c_np, f_np)
    hu_c = compute_hu_metrics(norm_to_hu_np(c_np), norm_to_hu_np(f_np))
    print(f"Model A (With x0 Clipping): PSNR = {fid_c['psnr_body_db']:.2f} dB, Body MAE = {hu_c['mae_body_hu']:.1f} HU")

if __name__ == "__main__":
    run_investigation()
