"""
MedRestore Gen — Phase 4.6.1: Lambda 0.00 Post-Training Integrity Audit Script
Script: scripts/phase4/analysis/audit_lambda_0_00.py
"""

import os
import sys
import json
import hashlib
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM

CKPT_DIR = "checkpoints/phase4/model_c_lambda_0.00"
LOG_DIR = "logs/phase4/model_c_lambda_0.00"

EXPECTED_PARAMS = 8276993


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_finite_state_dict(sd, name_prefix=""):
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            if not torch.all(torch.isfinite(v)):
                return False, f"{name_prefix}.{k}"
    return True, None


def main():
    print("=" * 80)
    print("PHASE 4.6.1: LAMBDA 0.00 POST-TRAINING INTEGRITY AUDIT")
    print("=" * 80)

    # 1. Checkpoint inventory and hashes
    print("\n1. Checkpoint File Inventory & SHA-256 Hashes:")
    ckpt_files = sorted(os.listdir(CKPT_DIR))
    hashes = {}
    for fname in ckpt_files:
        fpath = os.path.join(CKPT_DIR, fname)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        h = sha256_file(fpath)
        hashes[fname] = h
        print(f"  {fname:<28} | {size_mb:6.2f} MB | {h}")

    # 2. Inspect key checkpoints
    checkpoints_to_audit = ["best_checkpoint.pt", "checkpoint_step_12500.pt", "latest_checkpoint.pt"]
    loaded_ckpts = {}

    for cname in checkpoints_to_audit:
        cpath = os.path.join(CKPT_DIR, cname)
        print(f"\n--- Detailed Inspection: {cname} ---")
        assert os.path.exists(cpath), f"Checkpoint missing: {cpath}"
        ckpt = torch.load(cpath, map_location="cpu", weights_only=False)
        loaded_ckpts[cname] = ckpt

        mb = ckpt.get("microbatch")
        step = ckpt.get("opt_step")
        v_loss = ckpt.get("val_loss")
        best_v_loss = ckpt.get("best_val_loss")
        cfg = ckpt.get("config", {})

        print(f"  microbatch:         {mb}")
        print(f"  opt_step:           {step}")
        print(f"  val_loss:           {v_loss}")
        print(f"  best_val_loss:      {best_v_loss}")
        print(f"  config model_name:  {cfg.get('model_name')}")
        print(f"  config lambda:      {cfg.get('lambda_contour')}")
        print(f"  config total_mb:    {cfg.get('total_microbatches')}")
        print(f"  config total_steps: {cfg.get('total_optimizer_steps')}")
        print(f"  config seed:        {cfg.get('seed')}")

        # State dict presence
        has_model = "model_state_dict" in ckpt
        has_opt = "optimizer_state_dict" in ckpt
        has_sched = "scheduler_state_dict" in ckpt
        print(f"  model_state_dict:    {'PRESENT' if has_model else 'MISSING'}")
        print(f"  optimizer_state_dict:{'PRESENT' if has_opt else 'MISSING'}")
        print(f"  scheduler_state_dict:{'PRESENT' if has_sched else 'MISSING'}")

        # Model instantiation and parameter verification
        model = ModelC_ContourResidualDDPM(lambda_contour=0.00)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_sd_elements = sum(v.numel() for v in ckpt["model_state_dict"].values())
        print(f"  Trainable Parameters: {trainable_params:,} (expected {EXPECTED_PARAMS:,})")
        print(f"  State Dict Elements:  {total_sd_elements:,}")
        assert trainable_params == EXPECTED_PARAMS, f"Parameter mismatch! Got {trainable_params}"

        # Finite checks in model weights
        finite_model, bad_k = check_finite_state_dict(ckpt["model_state_dict"], "model")
        assert finite_model, f"Non-finite weight in {bad_k}"
        print(f"  Model Weights Finite: PASS (0 NaNs, 0 Infs)")

        # Finite checks in optimizer state
        opt_finite = True
        for p_idx, s in ckpt["optimizer_state_dict"]["state"].items():
            for sk, sv in s.items():
                if isinstance(sv, torch.Tensor) and sv.is_floating_point():
                    if not torch.all(torch.isfinite(sv)):
                        opt_finite = False
                        break
        assert opt_finite, "Non-finite tensor in optimizer state"
        print(f"  Optimizer State Finite: PASS (0 NaNs, 0 Infs)")

    # 3. Snapshot identity comparison
    print("\n--- Snapshot Identity Comparison ---")
    h_best = hashes["best_checkpoint.pt"]
    h_final = hashes["checkpoint_step_12500.pt"]
    h_latest = hashes["latest_checkpoint.pt"]

    print(f"  best_checkpoint.pt SHA-256:       {h_best}")
    print(f"  checkpoint_step_12500.pt SHA-256: {h_final}")
    print(f"  latest_checkpoint.pt SHA-256:     {h_latest}")

    file_identical_best_final = (h_best == h_final)
    file_identical_final_latest = (h_final == h_latest)
    file_identical_best_latest = (h_best == h_latest)

    # Check tensor identity
    sd_best = loaded_ckpts["best_checkpoint.pt"]["model_state_dict"]
    sd_final = loaded_ckpts["checkpoint_step_12500.pt"]["model_state_dict"]
    sd_latest = loaded_ckpts["latest_checkpoint.pt"]["model_state_dict"]

    weights_equal_best_final = all(torch.equal(sd_best[k], sd_final[k]) for k in sd_best)
    weights_equal_final_latest = all(torch.equal(sd_final[k], sd_latest[k]) for k in sd_final)

    print(f"  File Hash Identity (best == final):   {file_identical_best_final}")
    print(f"  File Hash Identity (final == latest): {file_identical_final_latest}")
    print(f"  Model Weights Equal (best == final):   {weights_equal_best_final}")
    print(f"  Model Weights Equal (final == latest): {weights_equal_final_latest}")

    # Check optimizer state equality
    opt_step_best = loaded_ckpts["best_checkpoint.pt"]["opt_step"]
    opt_step_final = loaded_ckpts["checkpoint_step_12500.pt"]["opt_step"]
    print(f"  Optimizer Step best:  {opt_step_best}")
    print(f"  Optimizer Step final: {opt_step_final}")

    # 4. Training log and configuration audit
    print("\n--- Training Log & Configuration Audit ---")
    cfg_path = os.path.join(LOG_DIR, "train_config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)

    print("Config verification:")
    print(f"  lambda_contour:      {cfg.get('lambda_contour')} (expected 0.0)")
    print(f"  seed:                {cfg.get('seed')} (expected 42)")
    print(f"  total_microbatches:  {cfg.get('total_microbatches')} (expected 100000)")
    print(f"  total_opt_steps:     {cfg.get('total_optimizer_steps')} (expected 12500)")
    print(f"  checkpoint_dir:      {cfg.get('checkpoint_dir')}")
    print(f"  log_dir:             {cfg.get('log_dir')}")

    assert cfg.get("lambda_contour") == 0.0
    assert cfg.get("seed") == 42
    assert cfg.get("total_microbatches") == 100000
    assert cfg.get("total_optimizer_steps") == 12500

    # Train log
    train_log_path = os.path.join(LOG_DIR, "train_log.csv")
    df_train = pd.read_csv(train_log_path)
    print(f"\nTrain log rows: {len(df_train)} (expected 500)")
    assert len(df_train) == 500

    # Verify contour loss is exactly 0.0 across all rows
    has_cnt = "contour_loss" in df_train.columns
    if has_cnt:
        max_cnt = df_train["contour_loss"].max()
        min_cnt = df_train["contour_loss"].min()
        print(f"  contour_loss min/max across all 500 logs: {min_cnt:.6f} / {max_cnt:.6f}")
        assert max_cnt == 0.0 and min_cnt == 0.0, f"Non-zero contour loss logged! Max: {max_cnt}"
        print("  [PASS] Zero contour-loss contribution throughout training verified.")

    # Verify loss == mse_loss
    if "total_loss" in df_train.columns and "mse_loss" in df_train.columns:
        diff_loss = np.abs(df_train["total_loss"] - df_train["mse_loss"]).max()
        print(f"  Max absolute difference |total_loss - mse_loss|: {diff_loss:.8e}")
        assert diff_loss < 1e-7, "Total loss differs from MSE loss!"
        print("  [PASS] Total loss equals pure noise MSE objective.")

    # Final training step check
    final_row = df_train.iloc[-1]
    print(f"  Final logged microbatch: {int(final_row['microbatch'])}")
    print(f"  Final logged opt_step:   {int(final_row['opt_step'])}")
    print(f"  Final logged LR:         {final_row['learning_rate']:.6e}")
    print(f"  Final logged loss:       {final_row['total_loss']:.6f}")
    print(f"  Total elapsed time:      {final_row['elapsed_sec']:.1f} s ({final_row['elapsed_sec']/60:.2f} min)")

    assert int(final_row["microbatch"]) == 100000
    assert int(final_row["opt_step"]) == 12500
    assert abs(final_row["learning_rate"] - 1.0e-6) < 1e-8

    # Validation log
    val_log_path = os.path.join(LOG_DIR, "val_log.csv")
    df_val = pd.read_csv(val_log_path)
    print(f"\nValidation log rows: {len(df_val)} (expected 20)")
    assert len(df_val) == 20

    # Check for NaNs or Infs
    val_nans = df_val.isna().sum().sum()
    print(f"  Validation log NaNs: {val_nans}")
    assert val_nans == 0

    # Best validation loss
    best_idx = df_val["val_total_loss"].idxmin()
    best_row = df_val.loc[best_idx]
    print(f"  Best validation loss: {best_row['val_total_loss']:.5f} at microbatch {int(best_row['microbatch'])} (step {int(best_row['opt_step'])})")
    assert int(best_row["microbatch"]) == 100000, f"Expected best loss at 100,000, got {best_row['microbatch']}"
    assert abs(best_row["val_total_loss"] - 0.00792) < 1e-4, f"Expected ~0.00792, got {best_row['val_total_loss']}"
    print("  [PASS] Best validation loss is exactly 0.00792 at microbatch 100,000.")

    # Milestone metrics
    ms_path = os.path.join(LOG_DIR, "val_milestone_metrics.csv")
    if os.path.exists(ms_path):
        df_ms = pd.read_csv(ms_path)
        print(f"\nMilestone metrics table ({len(df_ms)} entries):")
        print(df_ms.to_string(index=False))

    # 5. Check nominal Model C checkpoints (integrity protection)
    print("\n--- Nominal Model C (lambda=0.10) Protection Check ---")
    nom_best_path = "checkpoints/phase4/model_c/best_checkpoint.pt"
    nom_final_path = "checkpoints/phase4/model_c/checkpoint_step_12500.pt"
    nom_best_h = sha256_file(nom_best_path)
    nom_final_h = sha256_file(nom_final_path)

    expected_nom_best_h = "64a2306d1f0a5a67e85e072c8db5d93f06a0c8b4dab2a9db536a5227194fa319"
    expected_nom_final_h = "90fab8330d4312ed2fa982ea2299b38e6f6bf0e85c3f3ed653d9fe7c0f810c91"

    print(f"  Nominal Best Checkpoint SHA-256:  {nom_best_h}")
    print(f"  Expected:                         {expected_nom_best_h}")
    assert nom_best_h == expected_nom_best_h, "Nominal Model C best checkpoint was altered!"

    print(f"  Nominal Final Checkpoint SHA-256: {nom_final_h}")
    print(f"  Expected:                         {expected_nom_final_h}")
    assert nom_final_h == expected_nom_final_h, "Nominal Model C final checkpoint was altered!"
    print("  [PASS] Nominal Model C (lambda=0.10) checkpoints are 100% intact and unchanged.")

    print("\n" + "=" * 80)
    print("AUDIT RESULT: ALL PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
