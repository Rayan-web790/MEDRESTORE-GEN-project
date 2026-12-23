"""
MedRestore Gen — Phase 4.4.1: Authorized Model A Training Script
Script: scripts/phase4/training/train_model_a.py

Executes authorized Schedule A training for Model A (Conditional DDPM) only:
- Architecture: LightweightUNet (in_channels=2, out_channels=1, base_ch=64, time_dim=128)
- Weight Initialization: Random Gaussian/Xavier (Zero Pretrained Weights)
- Input: [x_t, y] in R^(2 x 128 x 128)
- Conditioning: Diffusion timestep t in [0, 999] and dose fraction d in {0.10, 0.25}
- Schedule A: 100,000 microbatches (12,500 optimizer steps, B_eff = 16)
- Checkpointing: Resumable latest, milestone, and best checkpoints based on validation loss
"""

import os
import sys
import time
import json
import math
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelA_ConditionalDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_hu_metrics,
    compute_contour_metrics
)
from torch.utils.data import DataLoader

# Configuration & Hyperparameters
CONFIG = {
    "model_name": "Model A (Conditional DDPM)",
    "domain": "image_intensity",
    "architecture": "LightweightUNet",
    "in_channels": 2,
    "out_channels": 1,
    "base_channels": 64,
    "time_dim": 128,
    "num_timesteps": 1000,
    "precision": "float32",
    "patch_size": 128,
    "microbatch_size": 2,
    "accum_steps": 8,
    "effective_batch_size": 16,
    "total_microbatches": 100000,
    "total_optimizer_steps": 12500,
    "val_interval_microbatches": 5000,   # Every 625 optimizer steps
    "log_interval_microbatches": 200,    # Must be divisible by accum_steps (8)
    "lr": 1.0e-4,
    "min_lr": 1.0e-6,
    "warmup_microbatches": 1000,         # 125 optimizer steps
    "weight_decay": 1.0e-4,
    "betas": [0.9, 0.999],
    "grad_clip_norm": 1.0,
    "seed": 42,
    "checkpoint_dir": "checkpoints/phase4/model_a",
    "log_dir": "logs/phase4/model_a",
    "viz_dir": "reports/phase4_model_development/visualizations/model_a"
}

def set_seeds(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_lr_scheduler(optimizer, warmup_steps, total_steps, base_lr, min_lr):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        decayed_lr = min_lr + (base_lr - min_lr) * cosine_decay
        return decayed_lr / base_lr
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def save_visualization(f_norm, n_norm, pred_norm, save_path, title_info=""):
    """Saves comparison figure: Reference, Noisy, Restored, Absolute Residual."""
    f_img = norm_to_hu(torch.from_numpy(f_norm)).squeeze().numpy()
    n_img = norm_to_hu(torch.from_numpy(n_norm)).squeeze().numpy()
    p_img = norm_to_hu(torch.from_numpy(pred_norm)).squeeze().numpy()
    err_img = np.abs(p_img - f_img)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    vmin, vmax = -1000.0, 1000.0  # Canonical display window

    im0 = axes[0].imshow(n_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Degraded Input\n{title_info}")
    axes[0].axis("off")

    im1 = axes[1].imshow(p_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("Model A Restored")
    axes[1].axis("off")

    im2 = axes[2].imshow(f_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[2].set_title("Full-Dose Reference")
    axes[2].axis("off")

    im3 = axes[3].imshow(err_img, cmap="hot", vmin=0.0, vmax=200.0)
    axes[3].set_title("Absolute Error (HU)")
    axes[3].axis("off")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    print("=" * 80)
    print("MEDRESTORE GEN — PHASE 4.4.1: MODEL A TRAINING")
    print("=" * 80)
    set_seeds(CONFIG["seed"])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CONFIG["log_dir"], exist_ok=True)
    os.makedirs(CONFIG["viz_dir"], exist_ok=True)
    
    # Save configuration snapshot
    config_save_path = os.path.join(CONFIG["log_dir"], "train_config.json")
    with open(config_save_path, "w") as f:
        json.dump(CONFIG, f, indent=2)
    print(f"Configuration snapshot saved to: {config_save_path}")

    # 1. Instantiate DataLoaders
    print("\nInitializing Training & Validation DataLoaders...")
    train_dataset = MultiDoseCTDataset(split="train", patch_size=CONFIG["patch_size"], seed=CONFIG["seed"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["microbatch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True
    )
    print(f"Training Dataset: {len(train_dataset)} samples across 39 patients")
    
    # Validation dataset (full slice for generative evaluation)
    val_dataset_full = MultiDoseCTDataset(split="val", patch_size=None, seed=CONFIG["seed"])
    # Validation dataset (patched for fast loss evaluation)
    val_dataset_patch = MultiDoseCTDataset(split="val", patch_size=CONFIG["patch_size"], seed=CONFIG["seed"])
    val_loader_fast = DataLoader(val_dataset_patch, batch_size=4, shuffle=False, num_workers=0)
    print(f"Validation Dataset: {len(val_dataset_full)} samples across 5 patients")

    # 2. Instantiate Model A
    print("\nInstantiating Model A (Conditional DDPM from scratch)...")
    model = ModelA_ConditionalDDPM(
        base_ch=CONFIG["base_channels"],
        time_dim=CONFIG["time_dim"],
        num_timesteps=CONFIG["num_timesteps"]
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model A Parameter Count: {total_params:,} (FP32: {total_params * 4 / (1024**2):.2f} MB)")
    if total_params != 8276993:
        raise ValueError(f"Model A parameter count mismatch! Expected 8,276,993, got {total_params}")

    # 3. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
        betas=tuple(CONFIG["betas"])
    )
    scheduler = get_lr_scheduler(
        optimizer,
        warmup_steps=CONFIG["warmup_microbatches"],
        total_steps=CONFIG["total_microbatches"],
        base_lr=CONFIG["lr"],
        min_lr=CONFIG["min_lr"]
    )

    # Logging trackers
    train_log_path = os.path.join(CONFIG["log_dir"], "train_log.csv")
    val_log_path = os.path.join(CONFIG["log_dir"], "val_log.csv")
    metrics_summary_path = os.path.join(CONFIG["log_dir"], "val_milestone_metrics.csv")
    
    train_records = []
    val_records = []
    milestone_metrics = []

    best_val_loss = float("inf")
    start_time = time.time()
    microbatch_idx = 0
    opt_step_idx = 0
    running_loss = 0.0
    running_loss_count = 0
    accum_count = 0
    optimizer.zero_grad()

    print(f"\nStarting Schedule A Training: {CONFIG['total_microbatches']:,} microbatches ({CONFIG['total_optimizer_steps']:,} optimizer steps)...")
    train_iter = iter(train_loader)

    while microbatch_idx < CONFIG["total_microbatches"]:
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        x_full = batch["full"].to(device)
        y = batch["noisy"].to(device)
        d = batch["dose_fraction"].to(device)

        # Forward loss
        loss = model.forward_loss(x_full, y, d)

        # Numerical safety check
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n[FATAL ERROR] Non-finite loss encountered at microbatch {microbatch_idx}: {loss.item()}")
            sys.exit(1)

        # Scaled backward for gradient accumulation
        loss_scaled = loss / float(CONFIG["accum_steps"])
        loss_scaled.backward()

        running_loss += loss.item()
        running_loss_count += 1
        accum_count += 1
        microbatch_idx += 1
        scheduler.step()

        # Optimizer step boundary
        if accum_count == CONFIG["accum_steps"]:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CONFIG["grad_clip_norm"])
            optimizer.step()
            optimizer.zero_grad()
            accum_count = 0
            opt_step_idx += 1

            current_lr = scheduler.get_last_lr()[0]

            # Periodic Training Log
            if microbatch_idx % CONFIG["log_interval_microbatches"] == 0:
                elapsed = time.time() - start_time
                avg_train_loss = running_loss / float(max(1, running_loss_count))
                running_loss = 0.0
                running_loss_count = 0
                vram_used = torch.cuda.memory_reserved(device) / (1024**2) if torch.cuda.is_available() else 0.0
                
                pct_complete = 100.0 * microbatch_idx / float(CONFIG["total_microbatches"])
                time_per_mb = elapsed / float(microbatch_idx)
                eta_sec = time_per_mb * (CONFIG["total_microbatches"] - microbatch_idx)
                
                print(f"[MB {microbatch_idx:6d}/{CONFIG['total_microbatches']}] "
                      f"(OptStep {opt_step_idx:5d}) "
                      f"Loss: {avg_train_loss:.5f} | "
                      f"GradNorm: {float(grad_norm):.3f} | "
                      f"LR: {current_lr:.2e} | "
                      f"VRAM: {vram_used:.0f}MB | "
                      f"ETA: {eta_sec/60:.1f}m ({pct_complete:.1f}%)")

                train_records.append({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "train_loss": avg_train_loss,
                    "grad_norm": float(grad_norm),
                    "learning_rate": current_lr,
                    "vram_reserved_mb": vram_used,
                    "elapsed_sec": elapsed
                })
                # Flush to CSV
                pd.DataFrame(train_records).to_csv(train_log_path, index=False)

        # Validation Checkpoint
        if microbatch_idx % CONFIG["val_interval_microbatches"] == 0 or microbatch_idx == CONFIG["total_microbatches"]:
            model.eval()
            print(f"\n--- VALIDATION CHECKPOINT AT MICROBATCH {microbatch_idx} (OptStep {opt_step_idx}) ---")
            val_start_time = time.time()
            val_losses = []
            
            with torch.no_grad():
                for v_batch in val_loader_fast:
                    vx_full = v_batch["full"].to(device)
                    vy = v_batch["noisy"].to(device)
                    vd = v_batch["dose_fraction"].to(device)
                    v_loss = model.forward_loss(vx_full, vy, vd)
                    val_losses.append(v_loss.item())

            mean_val_loss = float(np.mean(val_losses))
            val_duration = time.time() - val_start_time
            print(f"Validation Noise MSE: {mean_val_loss:.5f} (computed in {val_duration:.1f}s)")

            # Check if best model
            is_best = mean_val_loss < best_val_loss
            if is_best:
                best_val_loss = mean_val_loss
                print(f"★ NEW BEST MODEL! Validation Loss: {best_val_loss:.5f}")

            # Save latest checkpoint
            checkpoint_data = {
                "model_name": CONFIG["model_name"],
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": mean_val_loss,
                "best_val_loss": best_val_loss,
                "config": CONFIG
            }
            latest_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "latest_checkpoint.pt")
            torch.save(checkpoint_data, latest_ckpt_path)

            if is_best:
                best_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "best_checkpoint.pt")
                torch.save(checkpoint_data, best_ckpt_path)

            # Milestone Checkpoints & Full-Slice DDIM 50-step Evaluation
            # Evaluated at major milestones: 25k, 50k, 75k, 100k microbatches
            if microbatch_idx % 25000 == 0 or microbatch_idx == CONFIG["total_microbatches"]:
                periodic_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], f"checkpoint_step_{opt_step_idx}.pt")
                torch.save(checkpoint_data, periodic_ckpt_path)
                print(f"Saved periodic milestone checkpoint: {periodic_ckpt_path}")

                # Quantitative DDIM 50 evaluation on 5 representative validation slices (1 per val patient)
                print("Running milestone full-slice DDIM 50-step restoration on representative validation cohort...")
                # Slices chosen across patients <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>
                rep_indices = [0, 20, 40, 60, 80]
                slice_psnrs, slice_ssims, slice_maes, slice_rmses, slice_cnts = [], [], [], [], []

                for r_idx in rep_indices:
                    item = val_dataset_full[r_idx]
                    f_sl = item["full"].to(device).unsqueeze(0)  # (1, 1, 512, 512)
                    n_sl = item["noisy"].to(device).unsqueeze(0)  # (1, 1, 512, 512)
                    d_sl = item["dose_fraction"].to(device).unsqueeze(0)

                    # DDIM 50 sampling
                    with torch.no_grad():
                        restored_sl = model.restore(n_sl, d_sl, num_steps=50, use_ddim=True)

                    f_np = f_sl.squeeze().cpu().numpy()
                    n_np = n_sl.squeeze().cpu().numpy()
                    p_np = restored_sl.squeeze().cpu().numpy()

                    # Compute metrics
                    fid = compute_fidelity_metrics(p_np, f_np)
                    hu_m = compute_hu_metrics(norm_to_hu(torch.from_numpy(p_np)).numpy(),
                                              norm_to_hu(torch.from_numpy(f_np)).numpy())
                    cnt_m = compute_contour_metrics(torch.from_numpy(p_np), torch.from_numpy(f_np))

                    slice_psnrs.append(fid["psnr_body_db"])
                    slice_ssims.append(fid["ssim_body"])
                    slice_maes.append(hu_m["mae_body_hu"])
                    slice_rmses.append(hu_m["rmse_body_hu"])
                    slice_cnts.append(cnt_m["mae_gradient"])

                    # Save visual figure at 50k and 100k
                    if microbatch_idx in [50000, 100000]:
                        viz_file = os.path.join(
                            CONFIG["viz_dir"],
                            f"model_a_step{opt_step_idx}_{item['patient_id']}_{item['dose_condition']}.png"
                        )
                        save_visualization(
                            f_np, n_np, p_np, viz_file,
                            title_info=f"{item['patient_id']} ({item['dose_condition']}) | PSNR: {fid['psnr_body_db']:.2f}dB | MAE: {hu_m['mae_body_hu']:.1f}HU"
                        )

                avg_psnr = float(np.mean(slice_psnrs))
                avg_ssim = float(np.mean(slice_ssims))
                avg_mae = float(np.mean(slice_maes))
                avg_rmse = float(np.mean(slice_rmses))
                avg_cnt = float(np.mean(slice_cnts))

                print(f"★ MILESTONE METRICS (DDIM 50): Body PSNR: {avg_psnr:.2f} dB | "
                      f"Body SSIM: {avg_ssim:.3f} | Body MAE: {avg_mae:.1f} HU | "
                      f"Body RMSE: {avg_rmse:.1f} HU | Contour MAE: {avg_cnt:.4f}")

                milestone_metrics.append({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "val_noise_mse": mean_val_loss,
                    "psnr_body_db": avg_psnr,
                    "ssim_body": avg_ssim,
                    "mae_body_hu": avg_mae,
                    "rmse_body_hu": avg_rmse,
                    "mae_gradient": avg_cnt
                })
                pd.DataFrame(milestone_metrics).to_csv(metrics_summary_path, index=False)

            val_records.append({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "val_noise_mse": mean_val_loss,
                "is_best": is_best
            })
            pd.DataFrame(val_records).to_csv(val_log_path, index=False)
            print("------------------------------------------------------------------------\n")

    total_training_time = time.time() - start_time
    print("=" * 80)
    print(f"TRAINING COMPLETE: 100,000 microbatches executed in {total_training_time:.1f}s ({total_training_time/60:.2f} minutes).")
    print(f"Best Validation Loss: {best_val_loss:.5f}")
    print(f"Checkpoints saved under: {CONFIG['checkpoint_dir']}")
    print(f"Logs saved under: {CONFIG['log_dir']}")
    print(f"Visualizations saved under: {CONFIG['viz_dir']}")
    print("=" * 80)

if __name__ == "__main__":
    main()
