"""Fold-specific P2+Sobel CV training script (Stage 3D)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.data.dataset import norm_to_hu
from scripts.phase4.models.losses import ContourLoss, StandardL1Loss
from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet

FOLD_DETAILS_PATH = "reports/research_continuation/stage3a/fold_details.json"

MICROBATCH_SIZE = 2
ACCUM_STEPS = 8
EFFECTIVE_BATCH_SIZE = 16
TOTAL_MICROBATCHES = 100000
LR = 1.0e-4
MIN_LR = 1.0e-6
WARMUP_MB = 1000
WEIGHT_DECAY = 1.0e-4
BETAS = [0.9, 0.999]
GRAD_CLIP = 1.0
SEED = 42
PATCH_SIZE = 128
LAMBDA_CONTOUR = 0.05
SOBEL_EPS = 1.0e-6


def set_seeds(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class FoldPatientDataset(torch.utils.data.Dataset):
    def __init__(self, patient_ids, patch_size=128, seed=42):
        import numpy as np
        from scripts.phase4.data.patch_sampling import extract_body_patch
        self.patient_ids = set(patient_ids)
        self.patch_size = patch_size
        self.rng = np.random.default_rng(seed)
        manifest_path = os.path.join(ROOT, "datasets/processed/phase4_multidose/dataset_manifest.csv")
        df = pd.read_csv(manifest_path)
        df = df[df["patient_id"].isin(self.patient_ids)].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError("No records for patients")
        self.records = df
        self.shard_cache = {}
        self.extract_body_patch = extract_body_patch

    def __len__(self):
        return len(self.records)

    def _get_shard(self, path):
        if path not in self.shard_cache:
            self.shard_cache[path] = torch.load(path, map_location="cpu", weights_only=False)
        return self.shard_cache[path]

    def __getitem__(self, idx):
        row = self.records.iloc[idx]
        shard = self._get_shard(row["shard_path"])
        s_rank = int(row["tensor_slice_index"])
        dose_cond = row["dose_condition"]
        d_frac = float(row["dose_fraction"])
        full_slice = shard["full_dose_normalized"][s_rank]
        if dose_cond == "sim_dose_25pct":
            noisy_slice = shard["sim_25pct_normalized"][s_rank]
        elif dose_cond == "sim_dose_10pct":
            noisy_slice = shard["sim_10pct_normalized"][s_rank]
        else:
            raise ValueError(dose_cond)
        if self.patch_size is not None:
            full_patch, noisy_patch = self.extract_body_patch(full_slice, noisy_slice, patch_size=self.patch_size, min_body_fraction=0.35, rng=self.rng)
        else:
            full_patch, noisy_patch = full_slice, noisy_slice
        return {
            "sample_id": row["sample_id"],
            "patient_id": row["patient_id"],
            "split": "fold",
            "slice_index": int(row["slice_index"]),
            "dose_condition": dose_cond,
            "dose_fraction": torch.tensor(d_frac, dtype=torch.float32),
            "full": full_patch.float(),
            "noisy": noisy_patch.float(),
        }


def get_lr_scheduler(optimizer, warmup_steps, total_steps, base_lr, min_lr):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        decayed_lr = min_lr + (base_lr - min_lr) * cosine_decay
        return decayed_lr / base_lr
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_loss(pred, target, l1_crit, contour_crit, lam):
    l_p2 = l1_crit(pred, target)
    l_sobel = contour_crit(pred, target)
    total = l_p2 + float(lam) * l_sobel
    return total, l_p2, l_sobel


def parse_args():
    parser = argparse.ArgumentParser(description="P2+Sobel CV Training")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--total_microbatches", type=int, default=TOTAL_MICROBATCHES)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--log_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    fold_id = str(args.fold)
    with open(os.path.join(ROOT, FOLD_DETAILS_PATH)) as f:
        details = json.load(f)
    fold = details[fold_id]
    train_ids = fold["train"]
    val_ids = fold["val"]
    test_ids = fold["test"]

    tr, va, te = set(train_ids), set(val_ids), set(test_ids)
    assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0

    tag = f"p2_sobel_cv_fold{fold_id}"
    ckpt_dir = args.checkpoint_dir or os.path.join(ROOT, "experiments/cv_2026/fold_1/p2_sobel")
    log_dir = args.log_dir or os.path.join(ROOT, "experiments/cv_2026/fold_1/p2_sobel")
    viz_dir = os.path.join(ROOT, f"reports/phase4_model_development/visualizations/{tag}")

    for d in [ckpt_dir, log_dir]:
        if os.path.exists(d) and any(os.path.isfile(os.path.join(d, f)) for f in os.listdir(d)):
            raise RuntimeError(f"Directory non-empty: {d}")

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)

    cfg = {
        "model_name": "P2+Sobel (CV fold)", "architecture": "LightweightUNet_1ch",
        "in_channels": 1, "out_channels": 1, "base_channels": 64, "time_dim": 128,
        "include_time_embed": False, "loss_type": "StandardL1 + lambda*ContourLoss",
        "lambda_contour": LAMBDA_CONTOUR, "sobel_eps": SOBEL_EPS, "precision": "float32",
        "patch_size": PATCH_SIZE, "microbatch_size": MICROBATCH_SIZE, "accum_steps": ACCUM_STEPS,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE, "total_microbatches": args.total_microbatches,
        "total_optimizer_steps": args.total_microbatches // ACCUM_STEPS,
        "val_interval_microbatches": 5000, "log_interval_microbatches": 200,
        "lr": LR, "min_lr": MIN_LR, "warmup_microbatches": WARMUP_MB,
        "weight_decay": WEIGHT_DECAY, "betas": BETAS, "grad_clip_norm": GRAD_CLIP,
        "seed": args.seed, "fold_id": int(fold_id),
        "train_patient_ids": train_ids, "val_patient_ids": val_ids, "test_patient_ids": test_ids,
        "checkpoint_dir": ckpt_dir, "log_dir": log_dir, "viz_dir": viz_dir,
        "fold_manifest_sha256": sha256_file(os.path.join(ROOT, FOLD_DETAILS_PATH)),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
    }

    set_seeds(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Fold {fold_id}: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")

    with open(os.path.join(log_dir, "train_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    train_dataset = FoldPatientDataset(train_ids, patch_size=PATCH_SIZE, seed=cfg["seed"])
    val_dataset_patch = FoldPatientDataset(val_ids, patch_size=PATCH_SIZE, seed=cfg["seed"])
    val_dataset_full = FoldPatientDataset(val_ids, patch_size=None, seed=cfg["seed"])
    train_loader = DataLoader(train_dataset, batch_size=MICROBATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader_fast = DataLoader(val_dataset_patch, batch_size=4, shuffle=False, num_workers=0)
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset_full)} samples")

    model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False).to(device)
    l1_crit = StandardL1Loss().to(device)
    contour_crit = ContourLoss(eps=SOBEL_EPS).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {total_params:,}")
    if total_params != 8259905:
        raise ValueError(f"Param mismatch: {total_params}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=tuple(BETAS))
    scheduler = get_lr_scheduler(optimizer, WARMUP_MB, args.total_microbatches, LR, MIN_LR)

    train_log_path = os.path.join(log_dir, "train_log.csv")
    val_log_path = os.path.join(log_dir, "val_log.csv")
    train_records, val_records = [], []
    best_val_loss = float("inf")
    microbatch_idx = 0
    opt_step_idx = 0
    running_total = 0.0
    running_l1 = 0.0
    running_sobel = 0.0
    running_count = 0
    accum_count = 0
    optimizer.zero_grad()
    start_time = time.time()
    train_iter = iter(train_loader)

    print(f"Starting P2+Sobel training: {args.total_microbatches} microbatches...")
    while microbatch_idx < args.total_microbatches:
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
        total_loss, l_p2, l_sobel = compute_loss(pred, x_full, l1_crit, contour_crit, LAMBDA_CONTOUR)
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"FATAL: non-finite loss at {microbatch_idx}")
            sys.exit(1)

        loss_scaled = total_loss / float(ACCUM_STEPS)
        loss_scaled.backward()
        running_total += total_loss.item()
        running_l1 += l_p2.item()
        running_sobel += l_sobel.item()
        running_count += 1
        accum_count += 1
        microbatch_idx += 1
        scheduler.step()

        if accum_count == ACCUM_STEPS:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad()
            accum_count = 0
            opt_step_idx += 1
            current_lr = scheduler.get_last_lr()[0]

            if microbatch_idx % 200 == 0:
                elapsed = time.time() - start_time
                avg_total = running_total / max(1, running_count)
                avg_l1 = running_l1 / max(1, running_count)
                avg_sobel = running_sobel / max(1, running_count)
                mb_per_sec = microbatch_idx / max(1e-6, elapsed)
                eta = (args.total_microbatches - microbatch_idx) / max(1e-6, mb_per_sec)
                train_records.append({"microbatch": microbatch_idx, "opt_step": opt_step_idx, "lr": current_lr, "loss_total": avg_total, "loss_l1": avg_l1, "loss_sobel": avg_sobel, "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm), "elapsed_sec": elapsed})
                print(f"[Step {opt_step_idx:5d} | MB {microbatch_idx:6d}/{args.total_microbatches}] Total: {avg_total:.5f} | L1: {avg_l1:.5f} | Sobel: {avg_sobel:.5f} | LR: {current_lr:.2e} | {mb_per_sec:.1f} mb/s | ETA: {eta/60:.1f} min")
                running_total = 0.0
                running_l1 = 0.0
                running_sobel = 0.0
                running_count = 0

        if microbatch_idx % 5000 == 0:
            print(f"\n--- Validation at MB {microbatch_idx} (Step {opt_step_idx}) ---")
            model.eval()
            val_totals, val_l1s, val_sobels = [], [], []
            with torch.no_grad():
                for b in val_loader_fast:
                    xf = b["full"].to(device)
                    yv = b["noisy"].to(device)
                    dv = b["dose_fraction"].to(device)
                    pred = model(yv, dv)
                    tot, l1v, sobv = compute_loss(pred, xf, l1_crit, contour_crit, LAMBDA_CONTOUR)
                    val_totals.append(tot.item())
                    val_l1s.append(l1v.item())
                    val_sobels.append(sobv.item())
            mean_val = float(np.mean(val_totals))
            elapsed = time.time() - start_time
            print(f"  Val Total: {mean_val:.5f} | Val L1: {np.mean(val_l1s):.5f} | Val Sobel: {np.mean(val_sobels):.5f} | Elapsed: {elapsed/60:.1f} min")
            val_records.append({"microbatch": microbatch_idx, "opt_step": opt_step_idx, "val_loss_total": mean_val, "val_loss_l1": float(np.mean(val_l1s)), "val_loss_sobel": float(np.mean(val_sobels)), "elapsed_sec": elapsed})

            latest_path = os.path.join(ckpt_dir, "latest_checkpoint.pt")
            torch.save({"microbatch": microbatch_idx, "opt_step": opt_step_idx, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(), "val_loss": mean_val, "best_val_loss": best_val_loss, "config": cfg}, latest_path)

            if mean_val < best_val_loss:
                best_val_loss = mean_val
                best_path = os.path.join(ckpt_dir, "best_checkpoint.pt")
                torch.save({"microbatch": microbatch_idx, "opt_step": opt_step_idx, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(), "val_loss": mean_val, "best_val_loss": best_val_loss, "config": cfg}, best_path)
                print(f"  >>> New best: {best_path} (Val Loss: {mean_val:.5f}) <<<")

            if microbatch_idx in [25000, 50000, 75000, 100000]:
                milestone_path = os.path.join(ckpt_dir, f"checkpoint_step_{opt_step_idx}.pt")
                torch.save({"microbatch": microbatch_idx, "opt_step": opt_step_idx, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(), "val_loss": mean_val, "best_val_loss": best_val_loss, "config": cfg}, milestone_path)
                print(f"  >>> Milestone: {milestone_path} <<<")

            pd.DataFrame(train_records).to_csv(train_log_path, index=False)
            pd.DataFrame(val_records).to_csv(val_log_path, index=False)
            print("-" * 80)

    total_time = time.time() - start_time
    print(f"\nP2+Sobel Fold {fold_id} complete! Time: {total_time/60:.2f} min, Best val: {best_val_loss:.5f}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
