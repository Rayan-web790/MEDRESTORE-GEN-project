"""RED-CNN CV training script (Stage 3C)."""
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
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.models.redcnn import REDCNN, count_parameters

FOLD_MANIFEST_PATH = "reports/research_continuation/stage3a/five_fold_patient_assignments.csv"
FOLD_DETAILS_PATH = "reports/research_continuation/stage3a/fold_details.json"

# RED-CNN architecture params (Stage 3B)
BASE_FILTERS = 64
PATCH_SIZE = 128
MICROBATCH_SIZE = 2
ACCUM_STEPS = 8
EFFECTIVE_BATCH_SIZE = 16
TOTAL_MICROBATCHES = 100000
LR = 1.0e-4
MIN_LR = 1.0e-6
WARMUP_MICROBATCHES = 1000
WEIGHT_DECAY = 1.0e-4
BETAS = [0.9, 0.999]
GRAD_CLIP_NORM = 1.0
SEED = 42

PROTECTED_DIRS = (
    "checkpoints/phase4/baseline_p2",
    "logs/phase4/baseline_p2",
    "checkpoints/phase4/baseline_redcnn",
    "logs/phase4/baseline_redcnn",
)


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


def load_fold_assignments(fold_id):
    """Load train/val/test patient IDs for a given fold."""
    fold_id = str(fold_id)
    with open(FOLD_DETAILS_PATH) as f:
        details = json.load(f)
    if fold_id not in details:
        raise ValueError(f"Fold {fold_id} not found in {FOLD_DETAILS_PATH}")
    fold = details[fold_id]
    train_ids = list(fold["train"])
    val_ids = list(fold["val"])
    test_ids = list(fold["test"])
    # Verify pairwise disjoint
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)
    if train_set & val_set:
        raise RuntimeError(f"Train/val overlap in fold {fold_id}: {train_set & val_set}")
    if train_set & test_set:
        raise RuntimeError(f"Train/test overlap in fold {fold_id}: {train_set & test_set}")
    if val_set & test_set:
        raise RuntimeError(f"Val/test overlap in fold {fold_id}: {val_set & test_set}")
    return train_ids, val_ids, test_ids


def get_lr_scheduler(optimizer, warmup_steps, total_steps, base_lr, min_lr):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        decayed_lr = min_lr + (base_lr - min_lr) * cosine_decay
        return decayed_lr / base_lr
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class FoldPatientDataset(Dataset):
    """Dataset that filters MultiDoseCTDataset records by patient ID list."""

    def __init__(self, patient_ids, patch_size=128, seed=42, base_dir="datasets/processed/phase4_multidose"):
        self.patient_ids = set(patient_ids)
        self.patch_size = patch_size
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.base_dir = base_dir

        manifest_path = os.path.join(base_dir, "dataset_manifest.csv")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

        df = pd.read_csv(manifest_path)
        # Filter to only the specified patients
        df = df[df["patient_id"].isin(self.patient_ids)].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"No records found for patients: {sorted(self.patient_ids)}")
        self.records = df
        self.shard_cache = {}

    def __len__(self):
        return len(self.records)

    def _get_shard_data(self, shard_rel_path):
        if shard_rel_path not in self.shard_cache:
            data = torch.load(shard_rel_path, map_location="cpu", weights_only=False)
            self.shard_cache[shard_rel_path] = data
            return data
        return self.shard_cache[shard_rel_path]

    def __getitem__(self, idx):
        row = self.records.iloc[idx]
        shard_path = row["shard_path"]
        s_rank = int(row["tensor_slice_index"])
        dose_cond = row["dose_condition"]
        d_frac = float(row["dose_fraction"])

        shard_data = self._get_shard_data(shard_path)
        full_slice = shard_data["full_dose_normalized"][s_rank]

        if dose_cond == "sim_dose_25pct":
            noisy_slice = shard_data["sim_25pct_normalized"][s_rank]
        elif dose_cond == "sim_dose_10pct":
            noisy_slice = shard_data["sim_10pct_normalized"][s_rank]
        else:
            raise ValueError(f"Unknown dose condition: {dose_cond}")

        from scripts.phase4.data.patch_sampling import extract_body_patch
        if self.patch_size is not None:
            full_patch, noisy_patch = extract_body_patch(
                full_slice, noisy_slice, patch_size=self.patch_size,
                min_body_fraction=0.35, rng=self.rng
            )
        else:
            full_patch = full_slice
            noisy_patch = noisy_slice

        return {
            "sample_id": row["sample_id"],
            "patient_id": row["patient_id"],
            "split": "fold",
            "slice_index": int(row["slice_index"]),
            "dose_condition": dose_cond,
            "dose_fraction": torch.tensor(d_frac, dtype=torch.float32),
            "full": full_patch.float(),
            "noisy": noisy_patch.float()
        }


def parse_args():
    parser = argparse.ArgumentParser(description="RED-CNN CV Training")
    parser.add_argument("--fold", type=int, required=True, help="Fold ID (1-5)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    parser.add_argument("--total_microbatches", type=int, default=TOTAL_MICROBATCHES, help="Total microbatches")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Override checkpoint dir")
    parser.add_argument("--log_dir", type=str, default=None, help="Override log dir")
    return parser.parse_args()


def _is_same_or_nested_path(candidate, protected):
    cand_norm = os.path.normcase(os.path.realpath(os.path.abspath(candidate)))
    prot_norm = os.path.normcase(os.path.realpath(os.path.abspath(protected)))
    try:
        common = os.path.commonpath([cand_norm, prot_norm])
        return common == prot_norm or common == cand_norm
    except ValueError:
        return False


def build_config(args):
    fold_id = args.fold
    tag = f"redcnn_cv_fold{fold_id}"
    ckpt_dir = args.checkpoint_dir or f"checkpoints/phase4/{tag}"
    log_dir = args.log_dir or f"logs/phase4/{tag}"
    viz_dir = f"reports/phase4_model_development/visualizations/{tag}"

    # Refuse to overwrite existing directories
    for d in [ckpt_dir, log_dir, viz_dir]:
        if os.path.exists(d) and os.listdir(d):
            raise RuntimeError(f"Output directory already exists and is non-empty: {d}")

    # Check protected dirs
    for d in [ckpt_dir, log_dir, viz_dir]:
        for protected in PROTECTED_DIRS:
            if _is_same_or_nested_path(d, protected):
                raise RuntimeError(f"Path {d} overlaps protected dir {protected}")

    cfg = {
        "model_name": "RED-CNN (CV fold)",
        "domain": "direct_image_regression",
        "architecture": "REDCNN",
        "in_channels": 1,
        "out_channels": 1,
        "base_filters": BASE_FILTERS,
        "loss_type": "StandardL1",
        "precision": "float32",
        "patch_size": PATCH_SIZE,
        "microbatch_size": MICROBATCH_SIZE,
        "accum_steps": ACCUM_STEPS,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "total_microbatches": args.total_microbatches,
        "total_optimizer_steps": args.total_microbatches // ACCUM_STEPS,
        "val_interval_microbatches": 5000,
        "log_interval_microbatches": 200,
        "lr": LR,
        "min_lr": MIN_LR,
        "warmup_microbatches": WARMUP_MICROBATCHES,
        "weight_decay": WEIGHT_DECAY,
        "betas": BETAS,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "seed": args.seed,
        "fold_id": fold_id,
        "checkpoint_dir": ckpt_dir,
        "log_dir": log_dir,
        "viz_dir": viz_dir,
        "fold_manifest_path": FOLD_MANIFEST_PATH,
        "fold_manifest_sha256": sha256_file(FOLD_MANIFEST_PATH),
        "script_path": os.path.abspath(__file__),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
    }
    return cfg, tag


def main():
    args = parse_args()
    cfg, tag = build_config(args)

    fold_id = args.fold
    train_ids, val_ids, test_ids = load_fold_assignments(fold_id)

    # Verify disjointness (already done in load_fold_assignments, but double-check)
    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0

    cfg["train_patient_ids"] = train_ids
    cfg["val_patient_ids"] = val_ids
    cfg["test_patient_ids"] = test_ids
    cfg["n_train_patients"] = len(train_ids)
    cfg["n_val_patients"] = len(val_ids)
    cfg["n_test_patients"] = len(test_ids)

    print("=" * 80)
    print(f"RED-CNN CV Training — Fold {fold_id}")
    print(f"Train: {len(train_ids)} patients, Val: {len(val_ids)}, Test (held out): {len(test_ids)}")
    print(f"Checkpoint dir: {cfg['checkpoint_dir']}")
    print(f"Log dir: {cfg['log_dir']}")
    print("=" * 80)

    set_seeds(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Create directories
    for d in [cfg["checkpoint_dir"], cfg["log_dir"], cfg["viz_dir"]]:
        os.makedirs(d, exist_ok=True)

    # Save config
    with open(os.path.join(cfg["log_dir"], "train_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # Instantiate datasets
    train_dataset = FoldPatientDataset(train_ids, patch_size=PATCH_SIZE, seed=cfg["seed"])
    val_dataset_patch = FoldPatientDataset(val_ids, patch_size=PATCH_SIZE, seed=cfg["seed"])
    val_dataset_full = FoldPatientDataset(val_ids, patch_size=None, seed=cfg["seed"])

    train_loader = DataLoader(train_dataset, batch_size=MICROBATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader_fast = DataLoader(val_dataset_patch, batch_size=4, shuffle=False, num_workers=0)

    print(f"Train dataset: {len(train_dataset)} samples across {len(train_ids)} patients")
    print(f"Val dataset: {len(val_dataset_full)} samples across {len(val_ids)} patients")

    # Instantiate model
    model = REDCNN(in_channels=1, out_channels=1, base_filters=BASE_FILTERS).to(device)
    n_params = count_parameters(model)
    print(f"REDCNN parameters: {n_params:,}")
    if n_params != 296641:
        raise ValueError(f"Parameter count mismatch: expected 296,641, got {n_params}")

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=tuple(cfg["betas"]))
    scheduler = get_lr_scheduler(optimizer, cfg["warmup_microbatches"], cfg["total_microbatches"], cfg["lr"], cfg["min_lr"])

    # Training state
    train_log_path = os.path.join(cfg["log_dir"], "train_log.csv")
    val_log_path = os.path.join(cfg["log_dir"], "val_log.csv")
    train_records = []
    val_records = []
    best_val_loss = float("inf")
    microbatch_idx = 0
    opt_step_idx = 0
    running_loss = 0.0
    running_loss_count = 0
    accum_count = 0
    optimizer.zero_grad()
    start_time = time.time()

    print(f"\nStarting RED-CNN training: {cfg['total_microbatches']:,} microbatches ({cfg['total_optimizer_steps']:,} opt steps)...")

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

        # RED-CNN has no dose conditioning; forward pass takes only noisy input
        pred = model(y)
        loss = torch.nn.functional.l1_loss(pred, x_full)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n[FATAL] Non-finite loss at microbatch {microbatch_idx}: {loss.item()}")
            sys.exit(1)

        loss_scaled = loss / float(cfg["accum_steps"])
        loss_scaled.backward()

        running_loss += loss.item()
        running_loss_count += 1
        accum_count += 1
        microbatch_idx += 1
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
                avg_loss = running_loss / float(max(1, running_loss_count))
                mb_per_sec = microbatch_idx / max(1e-6, elapsed)
                eta_sec = (cfg["total_microbatches"] - microbatch_idx) / max(1e-6, mb_per_sec)

                train_records.append({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "lr": current_lr,
                    "loss": avg_loss,
                    "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
                    "elapsed_sec": elapsed
                })
                print(f"[Step {opt_step_idx:5d} | MB {microbatch_idx:6d}/{cfg['total_microbatches']}] "
                      f"L1 Loss: {avg_loss:.5f} | LR: {current_lr:.2e} | "
                      f"GradNorm: {grad_norm:.3f} | {mb_per_sec:.1f} mb/s | ETA: {eta_sec/60:.1f} min")

                running_loss = 0.0
                running_loss_count = 0

        if microbatch_idx % cfg["val_interval_microbatches"] == 0:
            print(f"\n--- Validation at MB {microbatch_idx:,} (Step {opt_step_idx:,}) ---")
            model.eval()
            val_losses = []
            with torch.no_grad():
                for b in val_loader_fast:
                    x_f = b["full"].to(device)
                    y = b["noisy"].to(device)
                    pred = model(y)
                    vloss = torch.nn.functional.l1_loss(pred, x_f)
                    val_losses.append(vloss.item())
            mean_val_loss = float(np.mean(val_losses))

            elapsed = time.time() - start_time
            print(f"  Val L1 Loss: {mean_val_loss:.5f} | Elapsed: {elapsed/60:.1f} min")

            val_records.append({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "val_loss": mean_val_loss,
                "elapsed_sec": elapsed
            })

            # Save latest checkpoint
            latest_path = os.path.join(cfg["checkpoint_dir"], "latest_checkpoint.pt")
            torch.save({
                "microbatch": microbatch_idx,
                "opt_step": opt_step_idx,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": mean_val_loss,
                "best_val_loss": best_val_loss,
                "config": cfg,
            }, latest_path)

            # Save best checkpoint
            if mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                best_path = os.path.join(cfg["checkpoint_dir"], "best_checkpoint.pt")
                torch.save({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": mean_val_loss,
                    "best_val_loss": best_val_loss,
                    "config": cfg,
                }, best_path)
                print(f"  >>> New best checkpoint: {best_path} (Val Loss: {mean_val_loss:.5f}) <<<")

            # Save milestone checkpoints
            if microbatch_idx in [25000, 50000, 75000, 100000]:
                milestone_path = os.path.join(cfg["checkpoint_dir"], f"checkpoint_step_{opt_step_idx}.pt")
                torch.save({
                    "microbatch": microbatch_idx,
                    "opt_step": opt_step_idx,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": mean_val_loss,
                    "best_val_loss": best_val_loss,
                    "config": cfg,
                }, milestone_path)
                print(f"  >>> Milestone checkpoint: {milestone_path} <<<")

            pd.DataFrame(train_records).to_csv(train_log_path, index=False)
            pd.DataFrame(val_records).to_csv(val_log_path, index=False)
            print("-" * 80)

    total_time = time.time() - start_time
    print(f"\nRED-CNN Fold {fold_id} training complete! Time: {total_time/60:.2f} min")
    print(f"Best val loss: {best_val_loss:.5f}")


if __name__ == "__main__":
    main()
