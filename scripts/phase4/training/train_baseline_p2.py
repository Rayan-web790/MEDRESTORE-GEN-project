"""
MedRestore Gen — Phase 4.5: Baseline P2 Direct-Regression U-Net Training Script
Script: scripts/phase4/training/train_baseline_p2.py

Executes Schedule A training for Baseline P2 (Direct-Regression U-Net):
- Architecture: BaselineP2_DirectRegressionUNet (LightweightUNet, in_channels=1, out_channels=1, base_ch=64, time_dim=128, include_time_embed=False)
- Trainable Parameters: 8,259,905 (FP32: 31.51 MB, within 0.206% of diffusion backbone)
- Target: Full-dose clean CT image x_full in [-1.0, 1.0]
- Loss: Standard L1 Loss (MAE on normalized CT patches)
    L_total = ||x_full - x_hat||_1
- Input: Single-channel degraded CT patch y in R^(1 x 128 x 128)
- Conditioning: Dose condition fraction d in {0.10, 0.25} injected via ConditioningMLP
- Schedule A: 100,000 microbatches (12,500 optimizer steps, B_eff = 16)
- Checkpointing: Resumable latest, milestone (25k, 50k, 75k, 100k), and best validation loss
- Strict Isolation: Train partition (39 patients) only for optimization; Validation partition (5 patients) only for monitoring
- Held-Out Test Set: STRICTLY ZERO ACCESS (patients <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> are never touched)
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
from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_hu_metrics,
    compute_contour_metrics
)

# Configuration & Hyperparameters (matching Schedule A protocol)
CONFIG = {
    "model_name": "Baseline P2 (Direct-Regression U-Net)",
    "domain": "direct_image_regression",
    "architecture": "LightweightUNet_1ch",
    "in_channels": 1,
    "out_channels": 1,
    "base_channels": 64,
    "time_dim": 128,
    "include_time_embed": False,
    "loss_type": "StandardL1",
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
    "seed": 42,
    "checkpoint_dir": "checkpoints/phase4/baseline_p2",
    "log_dir": "logs/phase4/baseline_p2",
    "viz_dir": "reports/phase4_model_development/visualizations/baseline_p2"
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
    """Saves comparison figure: Degraded Input, P2 Restored, Full-Dose Reference, Absolute Error."""
    f_img = norm_to_hu(torch.from_numpy(f_norm)).squeeze().numpy()
    n_img = norm_to_hu(torch.from_numpy(n_norm)).squeeze().numpy()
    p_img = norm_to_hu(torch.from_numpy(pred_norm)).squeeze().numpy()
    err_img = np.abs(p_img - f_img)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    vmin, vmax = -1000.0, 1000.0

    axes[0].imshow(n_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Degraded Input\n{title_info}")
    axes[0].axis("off")

    axes[1].imshow(p_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("Baseline P2 Restored\nDirect U-Net")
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


def run_validation(model, val_loader_fast, val_dataset_full, device, microbatch_idx, viz_dir):
    """
    Evaluates validation loss on fast patch batches and detailed clinical metrics
    on full slices for diagnostic monitoring.
    """
    model.eval()
    val_l1_losses = []

    with torch.no_grad():
        for b in val_loader_fast:
            x_f = b["full"].to(device)
            y = b["noisy"].to(device)
            d = b["dose_fraction"].to(device)
            loss = model.forward_loss(x_f, y, d)
            val_l1_losses.append(loss.item())

    mean_val_loss = float(np.mean(val_l1_losses))

    # Evaluate full slices on canonical validation indices (1 per dose condition)
    sample_metrics = []
    full_indices = [0, 50]  # <LOCAL_PATIENT_ID> sim_dose_10pct and <LOCAL_PATIENT_ID> sim_dose_25pct
    with torch.no_grad():
        for idx in full_indices:
            item = val_dataset_full[idx]
            f_slice = item["full"].unsqueeze(0).to(device)
            n_slice = item["noisy"].unsqueeze(0).to(device)
            d_slice = item["dose_fraction"].unsqueeze(0).to(device)

            pred_slice = model.restore(n_slice, d_slice)

            f_np = f_slice.squeeze().cpu().numpy()
            n_np = n_slice.squeeze().cpu().numpy()
            p_np = pred_slice.squeeze().cpu().numpy()

            f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
            p_hu = norm_to_hu(torch.from_numpy(p_np)).numpy()

            body_mask = f_hu > -900.0
            low_mask = ~body_mask

            fid = compute_fidelity_metrics(p_np, f_np, body_mask=body_mask)
            diff = np.abs(p_hu - f_hu)
            mae_body = float(np.mean(diff[body_mask])) if np.any(body_mask) else float(np.mean(diff))
            mae_low = float(np.mean(diff[low_mask])) if np.any(low_mask) else float(np.mean(diff))
            cnt = compute_contour_metrics(torch.from_numpy(p_np), torch.from_numpy(f_np))

            sample_metrics.append({
                "patient_id": item["patient_id"],
                "dose_condition": item["dose_condition"],
                "psnr_body_db": fid["psnr_body_db"],
                "ssim_body": fid["ssim_body"],
                "mae_body_hu": mae_body,
                "mae_low_density_hu": mae_low,
                "contour_mae": cnt["mae_gradient"]
            })

            # Save visualization at milestone steps (25k, 50k, 75k, 100k)
            if microbatch_idx in [25000, 50000, 75000, 100000]:
                viz_path = os.path.join(
                    viz_dir,
                    f"p2_val_mb_{microbatch_idx:06d}_{item['patient_id']}_{item['dose_condition']}.png"
                )
                title = f"{item['patient_id']} ({item['dose_condition']}) | MB {microbatch_idx:,}"
                save_visualization(f_np, n_np, p_np, viz_path, title_info=title)

    avg_body_psnr = float(np.mean([m["psnr_body_db"] for m in sample_metrics]))
    avg_body_mae = float(np.mean([m["mae_body_hu"] for m in sample_metrics]))
    avg_low_mae = float(np.mean([m["mae_low_density_hu"] for m in sample_metrics]))
    avg_contour_mae = float(np.mean([m["contour_mae"] for m in sample_metrics]))

    return {
        "val_loss": mean_val_loss,
        "val_psnr_body": avg_body_psnr,
        "val_mae_body_hu": avg_body_mae,
        "val_mae_low_density_hu": avg_low_mae,
        "val_contour_mae": avg_contour_mae
    }


def main():
    parser = argparse.ArgumentParser(description="Baseline P2 (Direct-Regression U-Net) Training")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    parser.add_argument("--seed", type=int, default=CONFIG["seed"], help="Random seed")
    parser.add_argument("--total_microbatches", type=int, default=CONFIG["total_microbatches"], help="Total microbatches")
    args = parser.parse_args()

    CONFIG["seed"] = args.seed
    CONFIG["total_microbatches"] = args.total_microbatches
    CONFIG["total_optimizer_steps"] = args.total_microbatches // CONFIG["accum_steps"]

    print("=" * 80)
    print("MEDRESTORE GEN — PHASE 4.5: BASELINE P2 (DIRECT-REGRESSION U-NET) TRAINING")
    print(f"Output Checkpoints: {CONFIG['checkpoint_dir']}")
    print(f"Output Logs:        {CONFIG['log_dir']}")
    print("=" * 80)
    set_seeds(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    os.makedirs(CONFIG["log_dir"], exist_ok=True)
    os.makedirs(CONFIG["viz_dir"], exist_ok=True)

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

    # 2. Instantiate Baseline P2
    print("\nInstantiating Baseline P2 (Direct-Regression U-Net) from scratch...")
    model = BaselineP2_DirectRegressionUNet(
        base_ch=CONFIG["base_channels"],
        time_dim=CONFIG["time_dim"],
        use_smooth_l1=False
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Baseline P2 Parameter Count: {total_params:,} (FP32: {total_params * 4 / (1024**2):.2f} MB)")
    if total_params != 8259905:
        raise ValueError(f"Baseline P2 parameter count mismatch! Expected 8,259,905, got {total_params}")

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

        if os.path.isfile(train_log_path):
            train_records = pd.read_csv(train_log_path).to_dict("records")
        if os.path.isfile(val_log_path):
            val_records = pd.read_csv(val_log_path).to_dict("records")
        if os.path.isfile(metrics_summary_path):
            milestone_metrics = pd.read_csv(metrics_summary_path).to_dict("records")

    print(f"\nStarting Baseline P2 Training: {CONFIG['total_microbatches']:,} microbatches ({CONFIG['total_optimizer_steps']:,} optimizer steps)...")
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

        # Forward L1 loss
        loss = model.forward_loss(x_full, y, d)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n[FATAL ERROR] Non-finite loss encountered at microbatch {microbatch_idx}: loss={loss.item()}")
            sys.exit(1)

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

            if microbatch_idx % CONFIG["log_interval_microbatches"] == 0:
                elapsed = time.time() - start_time
                avg_loss = running_loss / float(max(1, running_loss_count))
                mb_per_sec = microbatch_idx / max(1e-6, elapsed)
                eta_sec = (CONFIG["total_microbatches"] - microbatch_idx) / max(1e-6, mb_per_sec)

                train_records.append({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "lr": current_lr,
                    "loss": avg_loss,
                    "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
                    "elapsed_sec": elapsed
                })
                print(f"[Step {opt_step_idx:5d} | MB {microbatch_idx:6d}/{CONFIG['total_microbatches']}] "
                      f"L1 Loss: {avg_loss:.5f} | LR: {current_lr:.2e} | "
                      f"GradNorm: {grad_norm:.3f} | {mb_per_sec:.1f} mb/s | ETA: {eta_sec/60:.1f} min")

                running_loss = 0.0
                running_loss_count = 0

        # Periodic Validation
        if microbatch_idx % CONFIG["val_interval_microbatches"] == 0:
            print(f"\n--- Running Periodic Validation at Microbatch {microbatch_idx:,} (Step {opt_step_idx:,}) ---")
            val_res = run_validation(
                model=model,
                val_loader_fast=val_loader_fast,
                val_dataset_full=val_dataset_full,
                device=device,
                microbatch_idx=microbatch_idx,
                viz_dir=CONFIG["viz_dir"]
            )
            v_loss = val_res["val_loss"]
            elapsed = time.time() - start_time

            print(f"  [Validation @ MB {microbatch_idx:,}] "
                  f"Val L1 Loss: {v_loss:.5f} | "
                  f"Body PSNR: {val_res['val_psnr_body']:.2f} dB | "
                  f"Body MAE: {val_res['val_mae_body_hu']:.1f} HU | "
                  f"Low-Density MAE: {val_res['val_mae_low_density_hu']:.1f} HU | "
                  f"Contour MAE: {val_res['val_contour_mae']:.4f}")

            val_records.append({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "val_loss": v_loss,
                "val_psnr_body": val_res["val_psnr_body"],
                "val_mae_body_hu": val_res["val_mae_body_hu"],
                "val_mae_low_density_hu": val_res["val_mae_low_density_hu"],
                "val_contour_mae": val_res["val_contour_mae"],
                "elapsed_sec": elapsed
            })

            # Save Latest Checkpoint
            latest_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "latest_checkpoint.pt")
            torch.save({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": v_loss,
                "best_val_loss": best_val_loss,
                "config": CONFIG
            }, latest_ckpt_path)

            # Save Best Checkpoint
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "best_checkpoint.pt")
                torch.save({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": v_loss,
                    "best_val_loss": best_val_loss,
                    "config": CONFIG
                }, best_ckpt_path)
                print(f"  >>> New Best Checkpoint saved to {best_ckpt_path} (Val Loss: {v_loss:.5f}) <<<")

            # Save Milestone Checkpoints
            if microbatch_idx in [25000, 50000, 75000, 100000]:
                milestone_ckpt_path = os.path.join(CONFIG["checkpoint_dir"], f"checkpoint_step_{opt_step_idx}.pt")
                torch.save({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": v_loss,
                    "best_val_loss": best_val_loss,
                    "config": CONFIG
                }, milestone_ckpt_path)
                print(f"  >>> Milestone Checkpoint saved to {milestone_ckpt_path} <<<")

                milestone_metrics.append({
                    "milestone_microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "val_loss": v_loss,
                    "psnr_body_db": val_res["val_psnr_body"],
                    "mae_body_hu": val_res["val_mae_body_hu"],
                    "mae_low_density_hu": val_res["val_mae_low_density_hu"],
                    "contour_mae": val_res["val_contour_mae"]
                })
                pd.DataFrame(milestone_metrics).to_csv(metrics_summary_path, index=False)

            # Persist CSV logs periodically
            pd.DataFrame(train_records).to_csv(train_log_path, index=False)
            pd.DataFrame(val_records).to_csv(val_log_path, index=False)
            print("-" * 80)

    total_training_time = time.time() - start_time
    print(f"\nBaseline P2 Training Complete! Total time: {total_training_time/60:.2f} minutes ({total_training_time:.1f} s)")
    print(f"Best Validation Loss: {best_val_loss:.5f}")


if __name__ == "__main__":
    main()
