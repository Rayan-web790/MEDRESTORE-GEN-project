"""
MedRestore Gen — Phase 4.5.1: Baseline P2 Checkpoint Integrity Audit
Script: scripts/phase4/analysis/audit_baseline_p2_checkpoints.py

Verifies:
  1. Metadata for best and final checkpoints (microbatch, step, val loss, config).
  2. Trainable parameter count (expected: 8,259,905).
  3. State dict completeness: model, optimizer, scheduler, config.
  4. Finite weight verification.
  5. Snapshot distinctness (best != final).
  6. SHA-256 hashes for all checkpoint files.
  7. Scheduler call order and warmup/cosine schedule analysis from training log.
"""

import os
import sys
import hashlib
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet

CKPT_DIR = "checkpoints/phase4/baseline_p2"
LOG_DIR = "logs/phase4/baseline_p2"

EXPECTED_BEST_MB = 75000
EXPECTED_BEST_STEP = 9375
EXPECTED_BEST_LOSS = 0.04334
EXPECTED_FINAL_MB = 100000
EXPECTED_FINAL_STEP = 12500
EXPECTED_FINAL_LOSS = 0.04515
EXPECTED_PARAMS = 8259905
TOLERANCE = 1e-4


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_finite(state_dict):
    for name, tensor in state_dict.items():
        if tensor.is_floating_point():
            if not torch.all(torch.isfinite(tensor)):
                return False, name
    return True, None


def audit_checkpoint(path, label, expected_mb, expected_step, expected_loss):
    print(f"\n--- Auditing: {label} ---")
    print(f"  Path: {path}")
    if not os.path.exists(path):
        print(f"  [FAIL] File not found.")
        return None

    size_mb = os.path.getsize(path) / (1024**2)
    h = sha256(path)
    print(f"  Size: {size_mb:.2f} MB")
    print(f"  SHA-256: {h}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    # Metadata
    mb = ckpt.get("microbatch", "MISSING")
    step = ckpt.get("opt_step", "MISSING")
    val_loss = ckpt.get("val_loss", "MISSING")
    best_loss = ckpt.get("best_val_loss", "MISSING")
    config = ckpt.get("config", {})

    print(f"  microbatch:        {mb}")
    print(f"  opt_step:          {step}")
    print(f"  val_loss:          {val_loss}")
    print(f"  best_val_loss:     {best_loss}")
    print(f"  model_name:        {config.get('model_name', 'N/A')}")
    print(f"  loss_type:         {config.get('loss_type', 'N/A')}")
    print(f"  total_microbatches:{config.get('total_microbatches', 'N/A')}")
    print(f"  total_opt_steps:   {config.get('total_optimizer_steps', 'N/A')}")
    print(f"  lr:                {config.get('lr', 'N/A')}")
    print(f"  warmup_microbatches:{config.get('warmup_microbatches', 'N/A')}")
    print(f"  accum_steps:       {config.get('accum_steps', 'N/A')}")
    print(f"  seed:              {config.get('seed', 'N/A')}")

    # Metadata checks
    mb_ok = mb == expected_mb
    step_ok = step == expected_step
    loss_ok = isinstance(val_loss, float) and abs(val_loss - expected_loss) < TOLERANCE
    print(f"\n  Microbatch check ({expected_mb}): {'PASS' if mb_ok else f'FAIL (got {mb})'}")
    print(f"  Step check ({expected_step}): {'PASS' if step_ok else f'FAIL (got {step})'}")
    print(f"  Val loss check ({expected_loss:.5f}): {'PASS' if loss_ok else f'FAIL (got {val_loss})'}")

    # State dict keys
    has_model = "model_state_dict" in ckpt
    has_opt = "optimizer_state_dict" in ckpt
    has_sched = "scheduler_state_dict" in ckpt
    print(f"  model_state_dict:  {'PRESENT' if has_model else 'MISSING'}")
    print(f"  optimizer_state_dict: {'PRESENT' if has_opt else 'MISSING'}")
    print(f"  scheduler_state_dict: {'PRESENT' if has_sched else 'MISSING'}")

    # Load model and count params
    model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_state = sum(v.numel() for v in ckpt["model_state_dict"].values())
    print(f"\n  Trainable params (from instantiated model): {trainable:,}")
    print(f"  State dict total elements: {total_state:,}")
    param_ok = trainable == EXPECTED_PARAMS
    print(f"  Parameter check ({EXPECTED_PARAMS:,}): {'PASS' if param_ok else f'FAIL (got {trainable})'}")

    # Finite check
    all_finite, bad_key = check_finite(ckpt["model_state_dict"])
    print(f"  All weights finite: {'PASS' if all_finite else f'FAIL at {bad_key}'}")

    # Test inference on dummy input
    with torch.no_grad():
        dummy_y = torch.zeros(1, 1, 512, 512)
        dummy_d = torch.tensor([0.10])
        out = model.restore(dummy_y, dummy_d)
    out_finite = torch.all(torch.isfinite(out)).item()
    print(f"  Dummy inference (512x512) finite: {'PASS' if out_finite else 'FAIL'}")

    return {
        "label": label,
        "path": path,
        "size_mb": size_mb,
        "sha256": h,
        "microbatch": mb,
        "opt_step": step,
        "val_loss": val_loss,
        "best_val_loss": best_loss,
        "trainable_params": trainable,
        "state_total_elements": total_state,
        "has_model": has_model,
        "has_optimizer": has_opt,
        "has_scheduler": has_sched,
        "all_finite": all_finite,
        "inference_finite": out_finite,
        "metadata_ok": mb_ok and step_ok and loss_ok
    }


def audit_training_log():
    """Inspect training log to verify scheduler behaviour."""
    print(f"\n{'='*70}")
    print("TRAINING LOG AUDIT")
    print(f"{'='*70}")

    train_log_path = os.path.join(LOG_DIR, "train_log.csv")
    val_log_path = os.path.join(LOG_DIR, "val_log.csv")
    config_path = os.path.join(LOG_DIR, "train_config.json")
    milestone_path = os.path.join(LOG_DIR, "val_milestone_metrics.csv")

    # Config
    if os.path.exists(config_path):
        import json
        with open(config_path) as f:
            cfg = json.load(f)
        print(f"\nSaved Config:")
        for k in ["model_name", "loss_type", "total_microbatches", "total_optimizer_steps",
                  "microbatch_size", "accum_steps", "effective_batch_size",
                  "lr", "min_lr", "warmup_microbatches", "weight_decay", "grad_clip_norm", "seed"]:
            print(f"  {k}: {cfg.get(k, 'N/A')}")

    # Train log
    if os.path.exists(train_log_path):
        df_train = pd.read_csv(train_log_path)
        print(f"\nTraining Log: {len(df_train)} rows")
        print(f"  Columns: {df_train.columns.tolist()}")
        print(f"\n  First 5 rows:")
        print(df_train.head(5).to_string())
        print(f"\n  Last 5 rows:")
        print(df_train.tail(5).to_string())

        # LR analysis
        if "lr" in df_train.columns:
            lr_start = df_train["lr"].iloc[0]
            lr_mid = df_train["lr"].iloc[len(df_train)//2]
            lr_end = df_train["lr"].iloc[-1]
            lr_max = df_train["lr"].max()
            print(f"\n  LR first log entry: {lr_start:.6e}")
            print(f"  LR midpoint:       {lr_mid:.6e}")
            print(f"  LR final:          {lr_end:.6e}")
            print(f"  LR max observed:   {lr_max:.6e}")

        # Gradient norm analysis
        if "grad_norm" in df_train.columns:
            gn_max = df_train["grad_norm"].max()
            gn_at_start = df_train["grad_norm"].iloc[0]
            gn_final = df_train["grad_norm"].iloc[-1]
            n_above_clip = (df_train["grad_norm"] > 1.0).sum()
            print(f"\n  Grad norm at first log: {gn_at_start:.4f}")
            print(f"  Grad norm max:          {gn_max:.4f}")
            print(f"  Grad norm at final log: {gn_final:.4f}")
            print(f"  Steps with grad_norm > 1.0 (pre-clip): {n_above_clip}")
            print(f"  NOTE: clip_grad_norm_ returns the PRE-CLIPPING gradient norm.")

    # Validation log
    if os.path.exists(val_log_path):
        df_val = pd.read_csv(val_log_path)
        print(f"\nValidation Log: {len(df_val)} rows")
        print(df_val[["microbatch", "opt_step", "val_loss", "val_psnr_body", "val_mae_body_hu"]].to_string())

    # Milestone metrics
    if os.path.exists(milestone_path):
        df_ms = pd.read_csv(milestone_path)
        print(f"\nMilestone Metrics ({len(df_ms)} entries):")
        print(df_ms.to_string())


def main():
    print("=" * 70)
    print("BASELINE P2 CHECKPOINT INTEGRITY AUDIT")
    print("=" * 70)

    results = {}

    # Audit all milestone checkpoints for size/hash
    print("\nAll checkpoint files in checkpoints/phase4/baseline_p2/:")
    for fname in sorted(os.listdir(CKPT_DIR)):
        fpath = os.path.join(CKPT_DIR, fname)
        size_mb = os.path.getsize(fpath) / (1024**2)
        h = sha256(fpath)
        print(f"  {fname:40s} | {size_mb:8.2f} MB | {h}")

    # Deep audit: best and final
    res_best = audit_checkpoint(
        os.path.join(CKPT_DIR, "best_checkpoint.pt"),
        "P2 Best (75k MB / Step 9,375)",
        EXPECTED_BEST_MB, EXPECTED_BEST_STEP, EXPECTED_BEST_LOSS
    )
    res_final = audit_checkpoint(
        os.path.join(CKPT_DIR, "checkpoint_step_12500.pt"),
        "P2 Final (100k MB / Step 12,500)",
        EXPECTED_FINAL_MB, EXPECTED_FINAL_STEP, EXPECTED_FINAL_LOSS
    )

    # Snapshot distinctness
    if res_best and res_final:
        print(f"\n--- Snapshot Distinctness ---")
        distinct = res_best["sha256"] != res_final["sha256"]
        print(f"  best SHA-256 == final SHA-256: {not distinct}")
        print(f"  Snapshots are DISTINCT: {'YES (PASS)' if distinct else 'NO (FAIL - identical files!)'}")

    # Training log audit
    audit_training_log()

    print(f"\n{'='*70}")
    print("AUDIT COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
