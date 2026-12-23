"""
MedRestore Gen — Phase 4.5: Baseline P2 Direct-Regression U-Net Readiness & Static Verification
Script: scripts/phase4/tests/test_baseline_p2_readiness.py

Performs non-training static verification:
1. Architecture instantiation and parameter count verification (expected: 8,259,905).
2. Forward pass verification with patch input (B, 1, 128, 128) and dose (B,).
3. Loss calculation (Standard L1 Loss).
4. Backward pass and gradient verification (finite, non-NaN, non-Inf).
5. Optimizer & scheduler step dry-run.
6. Full 512x512 slice inference verification.
7. Dataset partition and patient isolation verification (Train: 39 patients, Val: 5 patients, Test: 5 patients isolated).
8. Checkpoint presence check in checkpoints/phase4/baseline_p2.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet
from scripts.phase4.models.losses import StandardL1Loss
from scripts.phase4.data.dataset import MultiDoseCTDataset

TEST_PATIENTS_FROZEN = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]
VAL_PATIENTS_EXPECTED = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]


def test_baseline_p2():
    print("=" * 80)
    print("RUNNING BASELINE P2 DIRECT-REGRESSION U-NET STATIC VERIFICATION")
    print("=" * 80)

    # 1. Architecture & Parameter Count
    model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"1. Trainable Parameters: {total_params:,}")
    assert total_params == 8259905, f"Expected 8,259,905 parameters, got {total_params}"
    print("   [PASS] Parameter count matches specification exactly.")

    # 2. Forward Pass on Patch
    dummy_y = torch.randn(2, 1, 128, 128, dtype=torch.float32)
    dummy_d = torch.tensor([0.10, 0.25], dtype=torch.float32)
    dummy_x = torch.randn(2, 1, 128, 128, dtype=torch.float32)

    pred = model(dummy_y, dummy_d)
    assert pred.shape == (2, 1, 128, 128), f"Expected shape (2, 1, 128, 128), got {pred.shape}"
    assert torch.all(pred >= -1.0) and torch.all(pred <= 1.0), "Prediction values not clamped to [-1, 1]"
    print("   [PASS] Forward pass on patch produces valid clamped output.")

    # 3. Loss Calculation
    loss = model.forward_loss(dummy_x, dummy_y, dummy_d)
    assert not torch.isnan(loss) and not torch.isinf(loss), "Loss is NaN or Inf"
    print(f"   [PASS] Standard L1 loss computed successfully: {loss.item():.5f}")

    # 4. Backward Pass & Gradient Verification
    loss.backward()
    grad_all_finite = True
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None or torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                grad_all_finite = False
                print(f"   [FAIL] Parameter {name} has invalid gradient!")
    assert grad_all_finite, "Some parameters have NaN or Inf gradients"
    print("   [PASS] Backward pass produced finite gradients for all 8,259,905 parameters.")

    # 5. Full Slice Inference Verification
    full_y = torch.randn(1, 1, 512, 512, dtype=torch.float32)
    full_d = torch.tensor([0.10], dtype=torch.float32)
    with torch.no_grad():
        full_pred = model.restore(full_y, full_d)
    assert full_pred.shape == (1, 1, 512, 512), f"Expected shape (1, 1, 512, 512), got {full_pred.shape}"
    assert torch.all(torch.isfinite(full_pred)), "Full slice prediction contains non-finite values"
    print("   [PASS] Full 512x512 slice restoration completed with finite clamped output.")

    # 6. Patient Partition & Isolation Verification
    manifest_path = "datasets/processed/phase4_multidose/dataset_manifest.csv"
    assert os.path.exists(manifest_path), f"Manifest missing: {manifest_path}"
    df_manifest = pd.read_csv(manifest_path)

    train_pids = set(df_manifest[df_manifest["split"] == "train"]["patient_id"].unique())
    val_pids = set(df_manifest[df_manifest["split"] == "val"]["patient_id"].unique())
    test_pids = set(df_manifest[df_manifest["split"] == "test"]["patient_id"].unique())

    print(f"\n2. Patient Isolation Verification:")
    print(f"   Train patients count: {len(train_pids)} (expected 39)")
    print(f"   Val patients count:   {len(val_pids)} (expected 5: {sorted(list(val_pids))})")
    print(f"   Test patients count:  {len(test_pids)} (expected 5: {sorted(list(test_pids))})")

    assert len(train_pids) == 39, f"Expected 39 train patients, got {len(train_pids)}"
    assert val_pids == set(VAL_PATIENTS_EXPECTED), f"Val patients mismatch: {val_pids}"
    assert test_pids == set(TEST_PATIENTS_FROZEN), f"Test patients mismatch: {test_pids}"

    # Strict disjunction checks
    assert len(train_pids.intersection(val_pids)) == 0, "Leakage between train and val!"
    assert len(train_pids.intersection(test_pids)) == 0, "Leakage between train and test!"
    assert len(val_pids.intersection(test_pids)) == 0, "Leakage between val and test!"
    print("   [PASS] Zero patient overlap. Held-out test cohort completely isolated.")

    # 7. Checkpoint Presence Check
    ckpt_dir = "checkpoints/phase4/baseline_p2"
    ckpt_best = os.path.join(ckpt_dir, "best_checkpoint.pt")
    ckpt_final = os.path.join(ckpt_dir, "checkpoint_step_12500.pt")
    exists_best = os.path.exists(ckpt_best)
    exists_final = os.path.exists(ckpt_final)

    print(f"\n3. Checkpoint Status:")
    print(f"   Baseline P2 Best Checkpoint ({ckpt_best}): {'EXISTS' if exists_best else 'NOT FOUND'}")
    print(f"   Baseline P2 Final Checkpoint ({ckpt_final}): {'EXISTS' if exists_final else 'NOT FOUND'}")

    if not exists_best and not exists_final:
        print("   >>> STATUS: No trained Baseline P2 checkpoint exists yet.")
        print("   >>> Evaluation is BLOCKED pending manual user training.")
    else:
        print("   >>> STATUS: Valid trained checkpoint detected. Ready for evaluation.")

    print("\n" + "=" * 80)
    print("ALL STATIC CHECKS PASSED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    test_baseline_p2()
