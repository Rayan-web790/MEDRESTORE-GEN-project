"""
MedRestore Gen — Day 2: Additive Baseline P2 + Sobel Contour Training Script
Script: scripts/phase4/training/train_p2_sobel.py

Trains a direct-regression U-Net matching Baseline P2 (Schedule A) with the Model C
Sobel contour-preservation loss term:

    L_total = L_P2(x_hat, x_full) + lambda_contour * L_Sobel(x_hat, x_full)

where:
  - L_P2    = StandardL1Loss(x_hat, x_full)  [Mean Absolute Error on [-1.0, 1.0]]
  - L_Sobel = ContourLoss(x_hat, x_full)     [Sobel magnitude + 0.5*(gx + gy) L1]
  - x_hat   = BaselineP2_DirectRegressionUNet(y, d) = clamp(UNet(y, d), -1.0, 1.0)

Architecture, optimizer, LR schedule, training budget (100,000 microbatches / 12,500
optimizer steps, effective batch size 16), seed policy, and validation-only checkpoint
selection match `scripts/phase4/training/train_baseline_p2.py` exactly.

Strict Isolation:
  - Train split (39 patients, 780 records) for optimization only.
  - Val split (5 patients, 100 records) for checkpoint selection only.
  - Held-out test cohort (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>): strictly zero access.
  - Saves exclusively to isolated `p2_sobel_*` directories; never touches `baseline_p2`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_contour_metrics,
    compute_fidelity_metrics,
    compute_hu_metrics,
)
from scripts.phase4.models.losses import ContourLoss, StandardL1Loss
from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet

from scripts.phase4.data.split_loader import get_split_patients

TRAIN_PATIENTS_EXPECTED = 39
VAL_PATIENTS_EXPECTED = 5
TEST_PATIENTS_FORBIDDEN = get_split_patients("test", required=True)

PROTECTED_DIRS = (
    "checkpoints/phase4/baseline_p2",
    "logs/phase4/baseline_p2",
    "reports/phase4_model_development/visualizations/baseline_p2",
    "checkpoints/phase4/model_a",
    "checkpoints/phase4/model_b",
    "checkpoints/phase4/model_c",
    "checkpoints/phase4/model_c_lambda_0.00",
    "checkpoints/phase4/model_c_lambda_0.05",
    "checkpoints/phase4/model_c_lambda_0.20",
    "checkpoints/phase4/downstream",
)

# Base configuration matching Baseline P2 Schedule A protocol
BASE_CONFIG = {
    "model_name": "P2 + Sobel (Direct-Regression U-Net with Contour Loss)",
    "domain": "direct_image_regression_with_contour",
    "architecture": "LightweightUNet_1ch",
    "in_channels": 1,
    "out_channels": 1,
    "base_channels": 64,
    "time_dim": 128,
    "include_time_embed": False,
    "loss_type": "StandardL1 + lambda_contour * ContourLoss",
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
    "lambda_contour": None,
    "sobel_eps": 1.0e-6,
    "seed": 42,
    "checkpoint_dir": None,
    "log_dir": None,
    "viz_dir": None,
}


def set_seeds(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_lr_scheduler(optimizer, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float):
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        decayed_lr = min_lr + (base_lr - min_lr) * cosine_decay
        return decayed_lr / base_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _is_same_or_nested_path(candidate: str, protected: str) -> bool:
    cand_norm = os.path.normcase(os.path.realpath(os.path.abspath(candidate)))
    prot_norm = os.path.normcase(os.path.realpath(os.path.abspath(protected)))
    try:
        common = os.path.commonpath([cand_norm, prot_norm])
        return common == prot_norm or common == cand_norm
    except ValueError:
        return False


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baseline P2 + Sobel Contour Loss Training (Schedule A, 12,500 optimizer steps)."
    )
    parser.add_argument(
        "--lambda_contour",
        type=float,
        required=True,
        help=(
            "Required contour-loss weight lambda in L_total = L_P2 + lambda * L_Sobel. "
            "Existing Model C values in repo: 0.05 (primary candidate) or 0.10 (nominal default in losses.py)."
        ),
    )
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume.")
    parser.add_argument("--seed", type=int, default=BASE_CONFIG["seed"], help="Random seed. Default: 42.")
    parser.add_argument(
        "--total_microbatches",
        type=int,
        default=BASE_CONFIG["total_microbatches"],
        help="Total microbatches (8 microbatches = 1 optimizer step). Default: 100000.",
    )
    parser.add_argument(
        "--output_tag",
        type=str,
        default=None,
        help="Optional directory tag (defaults to p2_sobel_lambda_<lambda>).",
    )
    return parser.parse_args(argv)


def build_and_validate_config(args: argparse.Namespace) -> dict:
    lam = float(args.lambda_contour)
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError(f"--lambda_contour must be a finite positive float; got {args.lambda_contour!r}")

    total_mb = int(args.total_microbatches)
    if total_mb <= 0 or total_mb % BASE_CONFIG["accum_steps"] != 0:
        raise ValueError(
            f"--total_microbatches must be positive and divisible by accum_steps={BASE_CONFIG['accum_steps']}; got {total_mb}"
        )

    tag = (args.output_tag or f"p2_sobel_lambda_{lam:g}").strip()
    if not tag or "/" in tag or "\\" in tag or ".." in tag:
        raise ValueError(f"Invalid --output_tag: {tag!r}")

    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["lambda_contour"] = lam
    cfg["seed"] = int(args.seed)
    cfg["total_microbatches"] = total_mb
    cfg["total_optimizer_steps"] = total_mb // cfg["accum_steps"]
    cfg["checkpoint_dir"] = f"checkpoints/phase4/{tag}"
    cfg["log_dir"] = f"logs/phase4/{tag}"
    cfg["viz_dir"] = f"reports/phase4_model_development/visualizations/{tag}"

    for key in ("checkpoint_dir", "log_dir", "viz_dir"):
        for protected in PROTECTED_DIRS:
            if _is_same_or_nested_path(cfg[key], protected):
                raise ValueError(f"Configured {key}={cfg[key]!r} overlaps protected directory {protected!r}.")

    return cfg


def compute_p2_sobel_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    l1_criterion: StandardL1Loss,
    contour_criterion: ContourLoss,
    lambda_contour: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute L_total = L_P2(pred, target) + lambda_contour * L_Sobel(pred, target)."""
    l_p2 = l1_criterion(pred, target)
    l_sobel = contour_criterion(pred, target)
    total = l_p2 + float(lambda_contour) * l_sobel
    return total, l_p2, l_sobel


def _assert_no_test_patients(dataset: MultiDoseCTDataset, expected_split: str, expected_patients: int) -> None:
    pids = set(dataset.records["patient_id"].astype(str).unique())
    splits = set(dataset.records["split"].astype(str).unique())
    if splits != {expected_split}:
        raise RuntimeError(f"Unexpected split values in dataset: {splits} != {{{expected_split}}}")
    overlap = pids & TEST_PATIENTS_FORBIDDEN
    if overlap:
        raise RuntimeError(f"FORBIDDEN held-out test patients present in {expected_split} dataset: {sorted(overlap)}")
    if len(pids) != expected_patients:
        raise RuntimeError(f"Expected {expected_patients} patients in {expected_split}; found {len(pids)}")


def save_visualization(f_norm, n_norm, pred_norm, save_path, title_info=""):
    """Save comparison figure: Degraded Input, P2+Sobel Restored, Full-Dose Reference, Absolute Error."""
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
    axes[1].set_title("P2 + Sobel Restored\nDirect U-Net")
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


def run_validation(
    model: BaselineP2_DirectRegressionUNet,
    l1_criterion: StandardL1Loss,
    contour_criterion: ContourLoss,
    lambda_contour: float,
    val_loader_fast: DataLoader,
    val_dataset_full: MultiDoseCTDataset,
    device: torch.device,
    microbatch_idx: int,
    viz_dir: str,
) -> dict:
    """Evaluate validation loss on patch batches and diagnostic metrics on full validation slices."""
    model.eval()
    val_totals, val_l1s, val_sobels = [], [], []

    with torch.no_grad():
        for b in val_loader_fast:
            x_f = b["full"].to(device)
            y = b["noisy"].to(device)
            d = b["dose_fraction"].to(device)
            pred = model(y, d)
            tot, l1_val, sobel_val = compute_p2_sobel_loss(
                pred, x_f, l1_criterion, contour_criterion, lambda_contour
            )
            val_totals.append(tot.item())
            val_l1s.append(l1_val.item())
            val_sobels.append(sobel_val.item())

    mean_val_total = float(np.mean(val_totals))
    mean_val_l1 = float(np.mean(val_l1s))
    mean_val_sobel = float(np.mean(val_sobels))

    sample_metrics = []
    full_indices = [0, 50]  # Validation patient <LOCAL_PATIENT_ID>: sim_dose_10pct and sim_dose_25pct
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
                "contour_mae": cnt["mae_gradient"],
            })

            if microbatch_idx in [25000, 50000, 75000, 100000]:
                viz_path = os.path.join(
                    viz_dir,
                    f"p2_sobel_val_mb_{microbatch_idx:06d}_{item['patient_id']}_{item['dose_condition']}.png",
                )
                title = f"{item['patient_id']} ({item['dose_condition']}) | MB {microbatch_idx:,}"
                save_visualization(f_np, n_np, p_np, viz_path, title_info=title)

    return {
        "val_loss": mean_val_total,
        "val_l1_loss": mean_val_l1,
        "val_sobel_loss": mean_val_sobel,
        "val_psnr_body": float(np.mean([m["psnr_body_db"] for m in sample_metrics])),
        "val_mae_body_hu": float(np.mean([m["mae_body_hu"] for m in sample_metrics])),
        "val_mae_low_density_hu": float(np.mean([m["mae_low_density_hu"] for m in sample_metrics])),
        "val_contour_mae": float(np.mean([m["contour_mae"] for m in sample_metrics])),
    }


def main(argv=None) -> None:
    os.chdir(ROOT)
    args = parse_args(argv)
    cfg = build_and_validate_config(args)

    print("=" * 80)
    print(f"MEDRESTORE GEN — DAY 2: P2 + SOBEL TRAINING (lambda_contour={cfg['lambda_contour']})")
    print(f"Output Checkpoints: {cfg['checkpoint_dir']}")
    print(f"Output Logs:        {cfg['log_dir']}")
    print("=" * 80)
    set_seeds(cfg["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Schedule A training; no CUDA device detected.")
    device = torch.device("cuda:0")
    print(f"Target Device: {device} ({torch.cuda.get_device_name(0)})")

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["log_dir"], exist_ok=True)
    os.makedirs(cfg["viz_dir"], exist_ok=True)

    config_save_path = os.path.join(cfg["log_dir"], "train_config.json")
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"Configuration snapshot saved to: {config_save_path}")

    # 1. Instantiate Train & Validation DataLoaders (strict zero test access)
    print("\nInitializing Training & Validation DataLoaders...")
    train_dataset = MultiDoseCTDataset(split="train", patch_size=cfg["patch_size"], seed=cfg["seed"])
    _assert_no_test_patients(train_dataset, "train", TRAIN_PATIENTS_EXPECTED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["microbatch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    print(f"Training Dataset: {len(train_dataset)} samples across {TRAIN_PATIENTS_EXPECTED} patients")

    val_dataset_full = MultiDoseCTDataset(split="val", patch_size=None, seed=cfg["seed"])
    _assert_no_test_patients(val_dataset_full, "val", VAL_PATIENTS_EXPECTED)
    val_dataset_patch = MultiDoseCTDataset(split="val", patch_size=cfg["patch_size"], seed=cfg["seed"])
    _assert_no_test_patients(val_dataset_patch, "val", VAL_PATIENTS_EXPECTED)
    val_loader_fast = DataLoader(val_dataset_patch, batch_size=4, shuffle=False, num_workers=0)
    print(f"Validation Dataset: {len(val_dataset_full)} samples across {VAL_PATIENTS_EXPECTED} patients")

    # 2. Instantiate Direct-Regression U-Net & Losses
    print("\nInstantiating P2 + Sobel (Direct-Regression U-Net) from scratch...")
    model = BaselineP2_DirectRegressionUNet(
        base_ch=cfg["base_channels"],
        time_dim=cfg["time_dim"],
        use_smooth_l1=False,
    ).to(device)
    l1_criterion = StandardL1Loss().to(device)
    contour_criterion = ContourLoss(eps=cfg["sobel_eps"]).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameter Count: {total_params:,} (FP32: {total_params * 4 / (1024**2):.2f} MB)")
    if total_params != 8259905:
        raise ValueError(f"Parameter count mismatch! Expected 8,259,905, got {total_params}")

    # 3. Optimizer & Scheduler (identical to train_baseline_p2.py)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        betas=tuple(cfg["betas"]),
    )
    scheduler = get_lr_scheduler(
        optimizer,
        warmup_steps=cfg["warmup_microbatches"],
        total_steps=cfg["total_microbatches"],
        base_lr=cfg["lr"],
        min_lr=cfg["min_lr"],
    )

    train_log_path = os.path.join(cfg["log_dir"], "train_log.csv")
    val_log_path = os.path.join(cfg["log_dir"], "val_log.csv")
    metrics_summary_path = os.path.join(cfg["log_dir"], "val_milestone_metrics.csv")

    train_records = []
    val_records = []
    milestone_metrics = []

    best_val_loss = float("inf")
    start_time = time.time()
    microbatch_idx = 0
    opt_step_idx = 0
    running_total = 0.0
    running_l1 = 0.0
    running_sobel = 0.0
    running_count = 0
    accum_count = 0
    optimizer.zero_grad()

    if args.resume is not None and os.path.isfile(args.resume):
        print(f"Resuming training from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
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

    print(
        f"\nStarting P2 + Sobel Training: {cfg['total_microbatches']:,} microbatches "
        f"({cfg['total_optimizer_steps']:,} optimizer steps)..."
    )
    print(
        "[INFO] PyTorch may emit a single 'lr_scheduler.step() before optimizer.step()' "
        "startup warning on microbatch 1. This is expected and inherited verbatim from "
        "train_baseline_p2.py under 8-microbatch gradient accumulation so the 12,500 "
        "optimizer-step LR schedule matches original P2 exactly."
    )
    train_iter = iter(train_loader)

    while microbatch_idx < cfg["total_microbatches"]:
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        x_full = batch["full"].to(device)
        y = batch["noisy"].to(device)
        d = batch["dose_fraction"].to(device)

        pred = model(y, d)
        loss, l1_val, sobel_val = compute_p2_sobel_loss(
            pred, x_full, l1_criterion, contour_criterion, cfg["lambda_contour"]
        )

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n[FATAL ERROR] Non-finite loss encountered at microbatch {microbatch_idx}: loss={loss.item()}")
            sys.exit(1)

        loss_scaled = loss / float(cfg["accum_steps"])
        loss_scaled.backward()

        running_total += loss.item()
        running_l1 += l1_val.item()
        running_sobel += sobel_val.item()
        running_count += 1
        accum_count += 1
        microbatch_idx += 1
        # Inherited P2 / Schedule A convention: scheduler advances once per microbatch
        # (1,000 warmup / 100,000 total microbatches), bypassing lr_lambda(0)=0.0 so
        # optimizer step k (k=1..12,500) receives exact lr_lambda(8*k) matching P2.
        scheduler.step()

        if accum_count == cfg["accum_steps"]:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip_norm"])
            optimizer.step()
            optimizer.zero_grad()
            accum_count = 0
            opt_step_idx += 1

            current_lr = scheduler.get_last_lr()[0]

            if microbatch_idx % cfg["log_interval_microbatches"] == 0:
                elapsed = time.time() - start_time
                avg_total = running_total / float(max(1, running_count))
                avg_l1 = running_l1 / float(max(1, running_count))
                avg_sobel = running_sobel / float(max(1, running_count))
                mb_per_sec = microbatch_idx / max(1e-6, elapsed)
                eta_sec = (cfg["total_microbatches"] - microbatch_idx) / max(1e-6, mb_per_sec)

                train_records.append({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "lr": current_lr,
                    "loss": avg_total,
                    "l1_loss": avg_l1,
                    "sobel_loss": avg_sobel,
                    "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
                    "elapsed_sec": elapsed,
                })
                print(
                    f"[Step {opt_step_idx:5d} | MB {microbatch_idx:6d}/{cfg['total_microbatches']}] "
                    f"Tot: {avg_total:.5f} (L1: {avg_l1:.5f}, Sobel: {avg_sobel:.4f}) | "
                    f"LR: {current_lr:.2e} | GradNorm: {grad_norm:.3f} | "
                    f"{mb_per_sec:.1f} mb/s | ETA: {eta_sec/60:.1f} min"
                )

                running_total = 0.0
                running_l1 = 0.0
                running_sobel = 0.0
                running_count = 0

        if microbatch_idx % cfg["val_interval_microbatches"] == 0:
            print(f"\n--- Running Periodic Validation at Microbatch {microbatch_idx:,} (Step {opt_step_idx:,}) ---")
            val_res = run_validation(
                model=model,
                l1_criterion=l1_criterion,
                contour_criterion=contour_criterion,
                lambda_contour=cfg["lambda_contour"],
                val_loader_fast=val_loader_fast,
                val_dataset_full=val_dataset_full,
                device=device,
                microbatch_idx=microbatch_idx,
                viz_dir=cfg["viz_dir"],
            )
            v_loss = val_res["val_loss"]
            elapsed = time.time() - start_time

            print(
                f"  [Validation @ MB {microbatch_idx:,}] "
                f"Val Total Loss: {v_loss:.5f} (L1: {val_res['val_l1_loss']:.5f}, Sobel: {val_res['val_sobel_loss']:.4f}) | "
                f"Body PSNR: {val_res['val_psnr_body']:.2f} dB | "
                f"Body MAE: {val_res['val_mae_body_hu']:.1f} HU | "
                f"Low-Density MAE: {val_res['val_mae_low_density_hu']:.1f} HU | "
                f"Contour MAE: {val_res['val_contour_mae']:.4f}"
            )

            val_records.append({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "val_loss": v_loss,
                "val_l1_loss": val_res["val_l1_loss"],
                "val_sobel_loss": val_res["val_sobel_loss"],
                "val_psnr_body": val_res["val_psnr_body"],
                "val_mae_body_hu": val_res["val_mae_body_hu"],
                "val_mae_low_density_hu": val_res["val_mae_low_density_hu"],
                "val_contour_mae": val_res["val_contour_mae"],
                "elapsed_sec": elapsed,
            })

            latest_ckpt_path = os.path.join(cfg["checkpoint_dir"], "latest_checkpoint.pt")
            torch.save({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": v_loss,
                "val_l1_loss": val_res["val_l1_loss"],
                "val_sobel_loss": val_res["val_sobel_loss"],
                "best_val_loss": best_val_loss,
                "config": cfg,
            }, latest_ckpt_path)

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_ckpt_path = os.path.join(cfg["checkpoint_dir"], "best_checkpoint.pt")
                torch.save({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": v_loss,
                    "val_l1_loss": val_res["val_l1_loss"],
                    "val_sobel_loss": val_res["val_sobel_loss"],
                    "best_val_loss": best_val_loss,
                    "config": cfg,
                }, best_ckpt_path)
                print(f"  >>> New Best Checkpoint saved to {best_ckpt_path} (Val Total Loss: {v_loss:.5f}) <<<")

            if microbatch_idx in [25000, 50000, 75000, 100000]:
                milestone_ckpt_path = os.path.join(cfg["checkpoint_dir"], f"checkpoint_step_{opt_step_idx}.pt")
                torch.save({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": v_loss,
                    "val_l1_loss": val_res["val_l1_loss"],
                    "val_sobel_loss": val_res["val_sobel_loss"],
                    "best_val_loss": best_val_loss,
                    "config": cfg,
                }, milestone_ckpt_path)
                print(f"  >>> Milestone Checkpoint saved to {milestone_ckpt_path} <<<")

                milestone_metrics.append({
                    "milestone_microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "val_loss": v_loss,
                    "val_l1_loss": val_res["val_l1_loss"],
                    "val_sobel_loss": val_res["val_sobel_loss"],
                    "psnr_body_db": val_res["val_psnr_body"],
                    "mae_body_hu": val_res["val_mae_body_hu"],
                    "mae_low_density_hu": val_res["val_mae_low_density_hu"],
                    "contour_mae": val_res["val_contour_mae"],
                })
                pd.DataFrame(milestone_metrics).to_csv(metrics_summary_path, index=False)

            pd.DataFrame(train_records).to_csv(train_log_path, index=False)
            pd.DataFrame(val_records).to_csv(val_log_path, index=False)
            print("-" * 80)

    total_training_time = time.time() - start_time
    print(f"\nP2 + Sobel Training Complete! Total time: {total_training_time/60:.2f} minutes ({total_training_time:.1f} s)")
    print(f"Best Validation Total Loss: {best_val_loss:.5f}")


if __name__ == "__main__":
    main()
