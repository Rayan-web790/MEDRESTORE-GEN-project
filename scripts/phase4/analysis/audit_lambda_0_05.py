"""
Audit script for Model C Lambda 0.05 ablation run.
Script: scripts/phase4/analysis/audit_lambda_0_05.py
"""

import os
import sys
import hashlib
import json
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM

CHECKPOINT_DIR = "checkpoints/phase4/model_c_lambda_0.05"
LOG_DIR = "logs/phase4/model_c_lambda_0.05"

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("PHASE 4.6.2: LAMBDA 0.05 POST-TRAINING INTEGRITY AUDIT")
    print("=" * 80)

    # 1. Checkpoint inventory and SHA-256
    expected_files = [
        "best_checkpoint.pt",
        "checkpoint_step_12500.pt",
        "checkpoint_step_9375.pt",
        "checkpoint_step_6250.pt",
        "checkpoint_step_3125.pt",
        "latest_checkpoint.pt"
    ]
    
    print("\n1. Checkpoint File Inventory & SHA-256 Hashes:")
    ckpt_hashes = {}
    for fname in sorted(expected_files):
        fpath = os.path.join(CHECKPOINT_DIR, fname)
        assert os.path.isfile(fpath), f"Missing checkpoint: {fpath}"
        sz = os.path.getsize(fpath)
        h = sha256_file(fpath)
        ckpt_hashes[fname] = h
        print(f"  {fname:<28} | {sz/(1024**2):6.2f} MB ({sz:,} bytes) | {h}")

    # 2. Deep Checkpoint Inspection
    print("\n--- Detailed Inspection: best_checkpoint.pt ---")
    best_data = torch.load(os.path.join(CHECKPOINT_DIR, "best_checkpoint.pt"), map_location="cpu")
    print(f"  microbatch:         {best_data['microbatch']}")
    print(f"  opt_step:           {best_data['opt_step']}")
    print(f"  val_total_loss:     {best_data.get('val_total_loss')}")
    print(f"  best_val_loss:      {best_data.get('best_val_loss')}")
    print(f"  config lambda:      {best_data['config']['lambda_contour']}")
    print(f"  config seed:        {best_data['config']['seed']}")

    assert best_data["microbatch"] == 90000, f"Expected 90k, got {best_data['microbatch']}"
    assert best_data["opt_step"] == 11250, f"Expected 11250, got {best_data['opt_step']}"
    assert abs(best_data["val_total_loss"] - 0.01391) < 1e-4, f"Expected ~0.01391, got {best_data['val_total_loss']}"
    assert best_data["config"]["lambda_contour"] == 0.05

    print("\n--- Detailed Inspection: checkpoint_step_12500.pt ---")
    final_data = torch.load(os.path.join(CHECKPOINT_DIR, "checkpoint_step_12500.pt"), map_location="cpu")
    print(f"  microbatch:         {final_data['microbatch']}")
    print(f"  opt_step:           {final_data['opt_step']}")
    print(f"  val_total_loss:     {final_data.get('val_total_loss')}")
    print(f"  best_val_loss:      {final_data.get('best_val_loss')}")
    print(f"  config lambda:      {final_data['config']['lambda_contour']}")
    print(f"  config seed:        {final_data['config']['seed']}")

    assert final_data["microbatch"] == 100000, f"Expected 100k, got {final_data['microbatch']}"
    assert final_data["opt_step"] == 12500, f"Expected 12500, got {final_data['opt_step']}"
    assert abs(final_data["val_total_loss"] - 0.01420) < 1e-4, f"Expected ~0.01420, got {final_data['val_total_loss']}"
    assert final_data["config"]["lambda_contour"] == 0.05

    print("\n--- Detailed Inspection: latest_checkpoint.pt ---")
    latest_data = torch.load(os.path.join(CHECKPOINT_DIR, "latest_checkpoint.pt"), map_location="cpu")
    print(f"  microbatch:         {latest_data['microbatch']}")
    print(f"  opt_step:           {latest_data['opt_step']}")
    print(f"  val_total_loss:     {latest_data.get('val_total_loss')}")
    print(f"  best_val_loss:      {latest_data.get('best_val_loss')}")
    assert latest_data["microbatch"] == 100000
    assert latest_data["opt_step"] == 12500

    # 3. Model Architecture & Parameter Count
    model = ModelC_ContourResidualDDPM(base_ch=64, time_dim=128, num_timesteps=1000, lambda_contour=0.05)
    model.load_state_dict(best_data["model_state_dict"])
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_elements = sum(p.numel() for p in best_data["model_state_dict"].values())
    print(f"\nModel C architecture verification:")
    print(f"  Trainable parameters: {trainable_params:,} (expected 8,276,993)")
    print(f"  Total state dict elements: {total_elements:,} (expected 8,287,011)")
    assert trainable_params == 8276993
    assert total_elements == 8287011

    # Sanitization
    for name, p in model.named_parameters():
        assert not torch.isnan(p).any(), f"NaN in parameter {name}"
        assert not torch.isinf(p).any(), f"Inf in parameter {name}"
    print("  Model weights finite check: PASS (0 NaNs, 0 Infs)")

    # Optimizer state sanitization
    opt_state = best_data["optimizer_state_dict"]["state"]
    for s_id, s_dict in opt_state.items():
        for k, v in s_dict.items():
            if torch.is_tensor(v):
                assert not torch.isnan(v).any(), f"NaN in optimizer state tensor {s_id}:{k}"
                assert not torch.isinf(v).any(), f"Inf in optimizer state tensor {s_id}:{k}"
    print("  Optimizer state finite check: PASS (0 NaNs, 0 Infs)")

    # 4. Snapshot Distinctness: Best (90k) vs Final (100k)
    print("\n--- Snapshot Distinctness Analysis (Best vs Final) ---")
    best_weights = best_data["model_state_dict"]
    final_weights = final_data["model_state_dict"]
    diffs = []
    for k in best_weights.keys():
        if not torch.equal(best_weights[k], final_weights[k]):
            diff_val = (best_weights[k] - final_weights[k]).abs().max().item()
            diffs.append((k, diff_val))
    print(f"  Total parameter tensors: {len(best_weights)}")
    print(f"  Tensors differing between best (step 11250) and final (step 12500): {len(diffs)}")
    print(f"  Max absolute parameter difference: {max(d[1] for d in diffs):.6e}")
    print(f"  Best SHA-256:  {ckpt_hashes['best_checkpoint.pt']}")
    print(f"  Final SHA-256: {ckpt_hashes['checkpoint_step_12500.pt']}")
    assert len(diffs) > 0, "Expected best and final checkpoints to be distinct snapshots!"
    assert ckpt_hashes['best_checkpoint.pt'] != ckpt_hashes['checkpoint_step_12500.pt']
    print("  [PASS] Best and final checkpoints are genuinely distinct snapshots!")

    # Check latest == final weights
    latest_weights = latest_data["model_state_dict"]
    latest_diffs = [k for k in latest_weights if not torch.equal(latest_weights[k], final_weights[k])]
    print(f"  Tensors differing between final and latest: {len(latest_diffs)}")
    assert len(latest_diffs) == 0, "Expected latest and final to share identical weights!"
    print("  [PASS] Final (step 12500) and Latest checkpoints share identical model weights.")

    # 5. Training Log & Objective Verification
    print("\n--- Training Log & Objective Audit ---")
    with open(os.path.join(LOG_DIR, "train_config.json")) as f:
        cfg = json.load(f)
    print(f"  Config lambda_contour: {cfg['lambda_contour']}")
    print(f"  Config seed:           {cfg['seed']}")
    print(f"  Config total_mb:       {cfg['total_microbatches']}")
    print(f"  Config total_steps:    {cfg['total_optimizer_steps']}")
    assert cfg["lambda_contour"] == 0.05
    assert cfg["seed"] == 42
    assert cfg["total_microbatches"] == 100000
    assert cfg["total_optimizer_steps"] == 12500

    df_train = pd.read_csv(os.path.join(LOG_DIR, "train_log.csv"))
    print(f"\nTrain log rows: {len(df_train)} (expected 500)")
    assert len(df_train) == 500
    assert df_train.isna().sum().sum() == 0, "NaNs found in train_log.csv"

    # Verify contour loss positive throughout
    cnt_min = df_train["contour_loss"].min()
    cnt_max = df_train["contour_loss"].max()
    print(f"  Logged contour loss range: min={cnt_min:.4f}, max={cnt_max:.4f}")
    assert cnt_min > 0, "Expected non-zero contour loss throughout training!"

    # Gradient clipping check
    max_grad = df_train["grad_norm"].max()
    min_grad = df_train["grad_norm"].min()
    mean_grad = df_train["grad_norm"].mean()
    clipped_count = (df_train["grad_norm"] > 1.0).sum()
    print(f"  Grad norm range (pre-clipping): min={min_grad:.4f}, mean={mean_grad:.4f}, max={max_grad:.4f}")
    print(f"  Logged steps where pre-clip grad norm exceeded 1.0 (clipping active): {clipped_count}/{len(df_train)} ({clipped_count/len(df_train)*100:.1f}%)")

    final_train_row = df_train.iloc[-1]
    print(f"  Final logged microbatch: {int(final_train_row['microbatch'])}")
    print(f"  Final logged opt_step:   {int(final_train_row['opt_step'])}")
    print(f"  Final logged LR:         {final_train_row['learning_rate']:.6e}")
    print(f"  Final logged loss:       {final_train_row['total_loss']:.6f}")
    print(f"  Active optimization elapsed time: {final_train_row['elapsed_sec']:.1f} s ({final_train_row['elapsed_sec']/60:.2f} min)")

    assert int(final_train_row["microbatch"]) == 100000
    assert int(final_train_row["opt_step"]) == 12500
    assert abs(final_train_row["learning_rate"] - 1.0e-6) < 1e-8

    # 6. Validation Log Verification
    print("\n--- Validation Log Audit ---")
    df_val = pd.read_csv(os.path.join(LOG_DIR, "val_log.csv"))
    print(f"Validation log rows: {len(df_val)} (expected 20)")
    assert len(df_val) == 20
    assert df_val.isna().sum().sum() == 0, "NaNs found in val_log.csv"

    best_val_idx = df_val["val_total_loss"].idxmin()
    best_val_row = df_val.loc[best_val_idx]
    print(f"  Best validation total loss: {best_val_row['val_total_loss']:.5f} at microbatch {int(best_val_row['microbatch'])} (step {int(best_val_row['opt_step'])})")
    assert int(best_val_row["microbatch"]) == 90000
    assert int(best_val_row["opt_step"]) == 11250
    assert abs(best_val_row["val_total_loss"] - 0.01391) < 1e-4

    final_val_row = df_val.iloc[-1]
    print(f"  Final validation total loss: {final_val_row['val_total_loss']:.5f} at microbatch {int(final_val_row['microbatch'])} (step {int(final_val_row['opt_step'])})")
    assert int(final_val_row["microbatch"]) == 100000
    assert int(final_val_row["opt_step"]) == 12500
    assert abs(final_val_row["val_total_loss"] - 0.01420) < 1e-4

    # 7. Milestone Metrics Verification
    print("\n--- Milestone Metrics Audit & Terminal Reconciliation ---")
    df_ms = pd.read_csv(os.path.join(LOG_DIR, "val_milestone_metrics.csv"))
    print(f"Milestone table rows: {len(df_ms)} (expected 4)")
    assert len(df_ms) == 4
    print(df_ms.to_string(index=False))

    # Expected values from user terminal prompt:
    # 25k: Body PSNR 27.16, global PSNR 26.30, SSIM 0.564, MAE 116.3 HU, low-density MAE 85.3 HU, RMSE 149.2 HU, contour MAE 0.2494.
    # 50k: Body PSNR 25.56, global PSNR 22.95, SSIM 0.560, MAE 136.2 HU, low-density MAE 191.2 HU, RMSE 170.4 HU, contour MAE 0.2308.
    # 75k: Body PSNR 29.00, global PSNR 27.97, SSIM 0.632, MAE 88.1 HU, low-density MAE 69.8 HU, RMSE 114.8 HU, contour MAE 0.1920.
    # 100k: Body PSNR 28.82, global PSNR 28.04, SSIM 0.618, MAE 90.3 HU, low-density MAE 63.0 HU, RMSE 117.0 HU, contour MAE 0.1864.
    expected_ms = {
        25000: {"psnr_body_db": 27.16, "psnr_global_db": 26.30, "ssim_body": 0.564, "mae_body_hu": 116.3, "mae_low_density_hu": 85.3, "rmse_body_hu": 149.2, "mae_gradient": 0.2494},
        50000: {"psnr_body_db": 25.56, "psnr_global_db": 22.95, "ssim_body": 0.560, "mae_body_hu": 136.2, "mae_low_density_hu": 191.2, "rmse_body_hu": 170.4, "mae_gradient": 0.2308},
        75000: {"psnr_body_db": 29.00, "psnr_global_db": 27.97, "ssim_body": 0.632, "mae_body_hu": 88.1, "mae_low_density_hu": 69.8, "rmse_body_hu": 114.8, "mae_gradient": 0.1920},
        100000: {"psnr_body_db": 28.82, "psnr_global_db": 28.04, "ssim_body": 0.618, "mae_body_hu": 90.3, "mae_low_density_hu": 63.0, "rmse_body_hu": 117.0, "mae_gradient": 0.1864}
    }

    for _, row in df_ms.iterrows():
        mb = int(row["microbatch"])
        exp = expected_ms[mb]
        for k, v in exp.items():
            actual = row[k]
            if k in ["mae_gradient"]:
                fmt = f"{actual:.4f}"
                exp_fmt = f"{v:.4f}"
            elif k in ["ssim_body"]:
                fmt = f"{actual:.3f}"
                exp_fmt = f"{v:.3f}"
            elif k in ["mae_body_hu", "mae_low_density_hu", "rmse_body_hu"]:
                fmt = f"{actual:.1f}"
                exp_fmt = f"{v:.1f}"
            else:
                fmt = f"{actual:.2f}"
                exp_fmt = f"{v:.2f}"
            assert fmt == exp_fmt, f"Mismatch at MB {mb} for {k}: expected {exp_fmt}, got {fmt} (actual {actual})"
        print(f"  [PASS] Milestone {mb//1000}k metrics match terminal output exactly.")

    # 8. Check integrity of existing models
    print("\n--- Integrity Protection of Existing Runs ---")
    nom_best = sha256_file("checkpoints/phase4/model_c/best_checkpoint.pt")
    nom_final = sha256_file("checkpoints/phase4/model_c/checkpoint_step_12500.pt")
    assert nom_best == "64a2306d1f0a5a67e85e072c8db5d93f06a0c8b4dab2a9db536a5227194fa319", "Nominal Model C best modified!"
    assert nom_final == "90fab8330d4312ed2fa982ea2299b38e6f6bf0e85c3f3ed653d9fe7c0f810c91", "Nominal Model C final modified!"
    print("  [PASS] Nominal Model C (lambda=0.10) checkpoints are unchanged.")

    l0_best = sha256_file("checkpoints/phase4/model_c_lambda_0.00/best_checkpoint.pt")
    l0_final = sha256_file("checkpoints/phase4/model_c_lambda_0.00/checkpoint_step_12500.pt")
    assert l0_best == "2c9500ebd289587f0663595516917b5eae65c62a556bf549058460b0485a6236", "Lambda 0.00 best modified!"
    assert l0_final == "216a1a9819c4b092e605df2fc2626d8b8e49e43d92ed875a429627649b088211", "Lambda 0.00 final modified!"
    print("  [PASS] Lambda 0.00 checkpoints are unchanged.")

    print("\n================================================================================")
    print("AUDIT RESULT: ALL PASS")
    print("================================================================================")

if __name__ == "__main__":
    main()
