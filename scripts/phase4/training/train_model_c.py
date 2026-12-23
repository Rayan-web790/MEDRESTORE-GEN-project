"""
MedRestore Gen — Phase 4.4.2: Model C Training Script
Script: scripts/phase4/training/train_model_c.py

Executes Schedule A training for Model C (Contour-Preserving Residual DDPM):
- Architecture: LightweightUNet (in_channels=2, out_channels=1, base_ch=64, time_dim=128)
- Target: Clean Residual r_0 = x_full - y in [-2.0, 2.0]
- Loss: Joint Noise MSE + Cumulative-Signal-Weighted Contour Loss on Clean Reconstruction
    L_total = MSE(eps_hat, eps) + lambda_contour * alpha_bar_t * ContourLoss(x_0_hat, x_full)
    where x_0_hat = y + r_0_hat
- Input: [r_t, y] in R^(2 x 128 x 128)
- Conditioning: Diffusion timestep t in [0, 999] and dose fraction d in {0.10, 0.25}
- Schedule A: 100,000 microbatches (12,500 optimizer steps, B_eff = 16)
- Inference Restoration: x_hat = clip(y + r_hat, -1.0, 1.0)
- Checkpointing: Resumable latest, milestone (25k, 50k, 75k, 100k), and best validation loss
"""

import os
import sys
import time
import json
import math
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_hu_metrics,
    compute_contour_metrics
)

# Configuration & Hyperparameters
CONFIG = {
    "model_name": "Model C (Contour-Preserving Residual DDPM)",
    "domain": "residual_with_contour",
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
    "log_interval_microbatches": 200,    # Every 25 optimizer steps
    "lr": 1.0e-4,
    "min_lr": 1.0e-6,
    "warmup_microbatches": 1000,         # 125 optimizer steps
    "weight_decay": 1.0e-4,
    "betas": [0.9, 0.999],
    "grad_clip_norm": 1.0,
    "lambda_contour": 0.10,
    "seed": 42,
    "checkpoint_dir": "checkpoints/phase4/model_c",
    "log_dir": "logs/phase4/model_c",
    "viz_dir": "reports/phase4_model_development/visualizations/model_c"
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
    """Saves comparison figure: Degraded Input, Model C Restored, Reference, Absolute Residual."""
    f_img = norm_to_hu(torch.from_numpy(f_norm)).squeeze().numpy()
    n_img = norm_to_hu(torch.from_numpy(n_norm)).squeeze().numpy()
    p_img = norm_to_hu(torch.from_numpy(pred_norm)).squeeze().numpy()
    err_img = np.abs(p_img - f_img)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    vmin, vmax = -1000.0, 1000.0  # Canonical display window

    axes[0].imshow(n_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Degraded Input\n{title_info}")
    axes[0].axis("off")

    axes[1].imshow(p_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("Model C Restored\nContour-Preserved")
    axes[1].axis("off")

    axes[2].imshow(f_img, cmap="gray", vmin=vmin, vmax=vmax)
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
    parser = argparse.ArgumentParser(description="Model C (Contour-Preserving Residual DDPM) Training")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--lambda_contour", type=float, default=CONFIG["lambda_contour"], help="Contour loss weight")
    parser.add_argument("--total_microbatches", type=int, default=CONFIG["total_microbatches"], help="Total microbatches")
    parser.add_argument("--output_dir_suffix", type=str, default=None, help="Optional suffix to isolate ablation outputs")
    args = parser.parse_args()

    CONFIG["seed"] = args.seed
    CONFIG["lambda_contour"] = args.lambda_contour
    CONFIG["total_microbatches"] = args.total_microbatches
    CONFIG["total_optimizer_steps"] = args.total_microbatches // CONFIG["accum_steps"]

    # Separate directories for ablations to prevent overwriting baseline outputs
    if args.output_dir_suffix is not None:
        tag = f"model_c_{args.output_dir_suffix}"
        CONFIG["checkpoint_dir"] = f"checkpoints/phase4/{tag}"
        CONFIG["log_dir"] = f"logs/phase4/{tag}"
        CONFIG["viz_dir"] = f"reports/phase4_model_development/visualizations/{tag}"
    elif abs(args.lambda_contour - 0.10) > 1e-6:
        tag = f"model_c_lambda_{args.lambda_contour:g}"
        CONFIG["checkpoint_dir"] = f"checkpoints/phase4/{tag}"
        CONFIG["log_dir"] = f"logs/phase4/{tag}"
        CONFIG["viz_dir"] = f"reports/phase4_model_development/visualizations/{tag}"

    print("=" * 80)
    print(f"MEDRESTORE GEN — PHASE 4.4.2: MODEL C TRAINING (lambda_contour={CONFIG['lambda_contour']})")
    print(f"Output Checkpoints: {CONFIG['checkpoint_dir']}")
    print(f"Output Logs:        {CONFIG['log_dir']}")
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

    val_dataset_full = MultiDoseCTDataset(split="val", patch_size=None, seed=CONFIG["seed"])
    val_dataset_patch = MultiDoseCTDataset(split="val", patch_size=CONFIG["patch_size"], seed=CONFIG["seed"])
    val_loader_fast = DataLoader(val_dataset_patch, batch_size=4, shuffle=False, num_workers=0)
    print(f"Validation Dataset: {len(val_dataset_full)} samples across 5 patients")

    # 2. Instantiate Model C
    print(f"\nInstantiating Model C (lambda_contour={CONFIG['lambda_contour']}) from scratch...")
    model = ModelC_ContourResidualDDPM(
        base_ch=CONFIG["base_channels"],
        time_dim=CONFIG["time_dim"],
        num_timesteps=CONFIG["num_timesteps"],
        lambda_contour=CONFIG["lambda_contour"]
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model C Parameter Count: {total_params:,} (FP32: {total_params * 4 / (1024**2):.2f} MB)")
    if total_params != 8276993:
        raise ValueError(f"Model C parameter count mismatch! Expected 8,276,993, got {total_params}")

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
    running_total_loss = 0.0
    running_mse_loss = 0.0
    running_cnt_loss = 0.0
    running_loss_count = 0
    accum_count = 0
    optimizer.zero_grad()

    # Resume support
    if args.resume is not None and os.path.isfile(args.resume):
        print(f"Resuming training from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        microbatch_idx = checkpoint["microbatch"]
        opt_step_idx = checkpoint["opt_step"]
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        print(f"Resumed at microbatch {microbatch_idx} (opt step {opt_step_idx}), best val loss: {best_val_loss:.5f}")

        # Preserve existing CSV logs if available
        if os.path.isfile(train_log_path):
            train_records = pd.read_csv(train_log_path).to_dict("records")
        if os.path.isfile(val_log_path):
            val_records = pd.read_csv(val_log_path).to_dict("records")
        if os.path.isfile(metrics_summary_path):
            milestone_metrics = pd.read_csv(metrics_summary_path).to_dict("records")

    print(f"\nStarting Model C Training: {CONFIG['total_microbatches']:,} microbatches ({CONFIG['total_optimizer_steps']:,} optimizer steps)...")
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

        # Forward loss: joint noise MSE and contour loss on predicted clean image x_0_hat = y + r_0_hat
        total_loss, mse_loss, cnt_loss = model.forward_loss(x_full, y, d)

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"\n[FATAL ERROR] Non-finite loss encountered at microbatch {microbatch_idx}: total={total_loss.item()}")
            sys.exit(1)

        loss_scaled = total_loss / float(CONFIG["accum_steps"])
        loss_scaled.backward()

        running_total_loss += total_loss.item()
        running_mse_loss += mse_loss.item()
        running_cnt_loss += cnt_loss.item()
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

            if microbatch_idx % CONFIG["log_interval_microbatches"] == 0:
                elapsed = time.time() - start_time
                avg_total = running_total_loss / float(max(1, running_loss_count))
                avg_mse   = running_mse_loss / float(max(1, running_loss_count))
                avg_cnt   = running_cnt_loss / float(max(1, running_loss_count))
                running_total_loss = 0.0
                running_mse_loss = 0.0
                running_cnt_loss = 0.0
                running_loss_count = 0
                vram_used = torch.cuda.memory_reserved(device) / (1024**2) if torch.cuda.is_available() else 0.0

                pct_complete = 100.0 * microbatch_idx / float(CONFIG["total_microbatches"])
                time_per_mb = elapsed / float(max(1, microbatch_idx))
                eta_sec = time_per_mb * (CONFIG["total_microbatches"] - microbatch_idx)

                print(f"[MB {microbatch_idx:6d}/{CONFIG['total_microbatches']}] "
                      f"(OptStep {opt_step_idx:5d}) "
                      f"TotLoss: {avg_total:.5f} | "
                      f"MSE: {avg_mse:.5f} | "
                      f"CntLoss: {avg_cnt:.2f} | "
                      f"GradNorm: {float(grad_norm):.3f} | "
                      f"LR: {current_lr:.2e} | "
                      f"VRAM: {vram_used:.0f}MB | "
                      f"ETA: {eta_sec/60:.1f}m ({pct_complete:.1f}%)")

                train_records.append({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "total_loss": avg_total,
                    "mse_loss": avg_mse,
                    "contour_loss": avg_cnt,
                    "grad_norm": float(grad_norm),
                    "learning_rate": current_lr,
                    "vram_reserved_mb": vram_used,
                    "elapsed_sec": elapsed
                })
                pd.DataFrame(train_records).to_csv(train_log_path, index=False)

        # Validation Checkpoint
        if microbatch_idx % CONFIG["val_interval_microbatches"] == 0 or microbatch_idx == CONFIG["total_microbatches"]:
            model.eval()
            print(f"\n--- VALIDATION CHECKPOINT AT MICROBATCH {microbatch_idx} (OptStep {opt_step_idx}) ---")
            val_start_time = time.time()
            val_totals, val_mses, val_cnts = [], [], []

            with torch.no_grad():
                for v_batch in val_loader_fast:
                    vx_full = v_batch["full"].to(device)
                    vy = v_batch["noisy"].to(device)
                    vd = v_batch["dose_fraction"].to(device)
                    v_tot, v_mse, v_cnt = model.forward_loss(vx_full, vy, vd)
                    val_totals.append(v_tot.item())
                    val_mses.append(v_mse.item())
                    val_cnts.append(v_cnt.item())

            mean_val_total = float(np.mean(val_totals))
            mean_val_mse   = float(np.mean(val_mses))
            mean_val_cnt   = float(np.mean(val_cnts))
            val_duration = time.time() - val_start_time
            print(f"Validation Total Loss: {mean_val_total:.5f} (MSE: {mean_val_mse:.5f}, Contour: {mean_val_cnt:.2f}) in {val_duration:.1f}s")

            is_best = mean_val_total < best_val_loss
            if is_best:
                best_val_loss = mean_val_total
                print(f"★ NEW BEST MODEL! Validation Total Loss: {best_val_loss:.5f}")

            checkpoint_data = {
                "model_name": CONFIG["model_name"],
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_total_loss": mean_val_total,
                "val_mse_loss": mean_val_mse,
                "val_contour_loss": mean_val_cnt,
                "best_val_loss": best_val_loss,
                "config": CONFIG
            }
            latest_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "latest_checkpoint.pt")
            torch.save(checkpoint_data, latest_ckpt_path)

            if is_best:
                best_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "best_checkpoint.pt")
                torch.save(checkpoint_data, best_ckpt_path)

            # Milestone Checkpoints & Full-Slice DDIM 50-step Restoration Evaluation
            if microbatch_idx % 25000 == 0 or microbatch_idx == CONFIG["total_microbatches"]:
                periodic_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], f"checkpoint_step_{opt_step_idx}.pt")
                torch.save(checkpoint_data, periodic_ckpt_path)
                print(f"Saved periodic milestone checkpoint: {periodic_ckpt_path}")

                print("Running milestone full-slice DDIM 50-step restoration on representative validation cohort...")
                rep_indices = [0, 20, 40, 60, 80]
                slice_psnrs_body, slice_ssims_body = [], []
                slice_psnrs_glob, slice_ssims_glob = [], []
                slice_maes_body, slice_rmses_body = [], []
                slice_maes_low = []
                slice_cnts = []

                for r_idx in rep_indices:
                    item = val_dataset_full[r_idx]
                    f_sl = item["full"].to(device).unsqueeze(0)
                    n_sl = item["noisy"].to(device).unsqueeze(0)
                    d_sl = item["dose_fraction"].to(device).unsqueeze(0)

                    with torch.no_grad():
                        restored_sl = model.restore(n_sl, d_sl, num_steps=50, use_ddim=True)

                    f_np = f_sl.squeeze().cpu().numpy()
                    n_np = n_sl.squeeze().cpu().numpy()
                    p_np = restored_sl.squeeze().cpu().numpy()

                    f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
                    p_hu = norm_to_hu(torch.from_numpy(p_np)).numpy()
                    body_mask = f_hu > -900.0

                    fid = compute_fidelity_metrics(p_np, f_np, body_mask=body_mask)
                    hu_m = compute_hu_metrics(p_hu, f_hu, body_mask=body_mask)
                    cnt_m = compute_contour_metrics(torch.from_numpy(p_np), torch.from_numpy(f_np))

                    slice_psnrs_body.append(fid["psnr_body_db"])
                    slice_ssims_body.append(fid["ssim_body"])
                    slice_psnrs_glob.append(fid["psnr_global_db"])
                    slice_ssims_glob.append(fid["ssim_global"])
                    slice_maes_body.append(hu_m["mae_body_hu"])
                    slice_rmses_body.append(hu_m["rmse_body_hu"])
                    # Corrected low-density MAE: direct mask computation (threshold-defined low-density
                    # region: target_hu <= -900 HU; encompasses external air and aerated lung parenchyma).
                    # NOTE: hu_m.get("mae_air_hu", nan) was a bug — that key does not exist in
                    # compute_hu_metrics(); it always returned NaN. Fixed before Model C training.
                    _low_mask_c = ~body_mask
                    _diff_low_c = np.abs(p_hu - f_hu)
                    _mae_low_c = float(np.mean(_diff_low_c[_low_mask_c])) if np.any(_low_mask_c) else float("nan")
                    slice_maes_low.append(_mae_low_c)
                    slice_cnts.append(cnt_m["mae_gradient"])

                    if microbatch_idx in [50000, 100000]:
                        viz_file = os.path.join(
                            CONFIG["viz_dir"],
                            f"model_c_step{opt_step_idx}_{item['patient_id']}_{item['dose_condition']}.png"
                        )
                        save_visualization(
                            f_np, n_np, p_np, viz_file,
                            title_info=f"{item['patient_id']} ({item['dose_condition']}) | Body PSNR: {fid['psnr_body_db']:.2f}dB | Body MAE: {hu_m['mae_body_hu']:.1f}HU"
                        )

                avg_psnr_body = float(np.mean(slice_psnrs_body))
                avg_ssim_body = float(np.mean(slice_ssims_body))
                avg_psnr_glob = float(np.mean(slice_psnrs_glob))
                avg_ssim_glob = float(np.mean(slice_ssims_glob))
                avg_mae_body = float(np.mean(slice_maes_body))
                avg_rmse_body = float(np.mean(slice_rmses_body))
                avg_mae_low = float(np.mean(slice_maes_low))
                avg_cnt = float(np.mean(slice_cnts))

                print(f"★ MILESTONE METRICS (DDIM 50): Body PSNR: {avg_psnr_body:.2f} dB (Global: {avg_psnr_glob:.2f} dB) | "
                      f"Body SSIM: {avg_ssim_body:.3f} | Body MAE: {avg_mae_body:.1f} HU | "
                      f"Low-Density MAE: {avg_mae_low:.1f} HU | Body RMSE: {avg_rmse_body:.1f} HU | Contour MAE: {avg_cnt:.4f}")

                milestone_metrics.append({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "val_total_loss": mean_val_total,
                    "val_mse_loss": mean_val_mse,
                    "val_contour_loss": mean_val_cnt,
                    "psnr_body_db": avg_psnr_body,
                    "ssim_body": avg_ssim_body,
                    "psnr_global_db": avg_psnr_glob,
                    "ssim_global": avg_ssim_glob,
                    "mae_body_hu": avg_mae_body,
                    "rmse_body_hu": avg_rmse_body,
                    "mae_low_density_hu": avg_mae_low,
                    "mae_gradient": avg_cnt
                })
                pd.DataFrame(milestone_metrics).to_csv(metrics_summary_path, index=False)

            val_records.append({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "val_total_loss": mean_val_total,
                "val_mse_loss": mean_val_mse,
                "val_contour_loss": mean_val_cnt,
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
