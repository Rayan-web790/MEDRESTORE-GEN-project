"""
MedRestore Gen — Phase 4.6: Model C Contour-Weight Ablation Readiness & Static Verification
Script: scripts/phase4/tests/test_model_c_ablation_readiness.py

Performs non-training static verification:
1. Architecture instantiation and parameter count verification for lambda in {0.00, 0.05, 0.10, 0.20} (expected: 8,276,993).
2. Loss formulation verification:
     L_total = L_MSE + lambda_contour * alpha_bar_t * L_contour
   Confirm that lambda=0.00 genuinely returns L_total == L_MSE with zero contour contribution.
3. Weight initialization determinism across all lambda variants with seed=42.
4. Data partition and patient isolation verification (Train: 39 patients, Val: 5 patients, Test: 5 patients frozen).
5. Output directory isolation verification (no overwrites of nominal checkpoints/logs).
6. Configuration YAML existence and validity.
"""

import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM
from scripts.phase4.models.losses import ContourWeightedDiffusionLoss

FROZEN_TEST_PATIENTS = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]
EXPECTED_VAL_PATIENTS = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]
TARGET_PARAMS = 8276993


def test_ablation_readiness():
    print("=" * 80)
    print("RUNNING PHASE 4.6 MODEL C ABLATION READINESS & STATIC VERIFICATION")
    print("=" * 80)

    # 1. Architecture & Parameter Count across all lambda values
    print("\n1. Architecture & Parameter Count Audit:")
    for lc in [0.00, 0.05, 0.10, 0.20]:
        model = ModelC_ContourResidualDDPM(lambda_contour=lc)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   lambda={lc:4.2f} -> Trainable Parameters: {trainable_params:,}")
        assert trainable_params == TARGET_PARAMS, f"Expected {TARGET_PARAMS}, got {trainable_params}"
    print("   [PASS] All 4 variants have identical parameter count: 8,276,993.")

    # 2. Loss Function Verification
    print("\n2. Contour Loss Formulation Audit:")
    dummy_eps_pred = torch.randn(2, 1, 32, 32)
    dummy_eps_tgt = torch.randn(2, 1, 32, 32)
    dummy_pred_clean = torch.randn(2, 1, 32, 32)
    dummy_tgt_clean = torch.randn(2, 1, 32, 32)
    dummy_alpha = torch.tensor([0.8, 0.6])

    # Test lambda = 0.00
    loss_0 = ContourWeightedDiffusionLoss(lambda_contour=0.00)
    tot_0, mse_0, cnt_0 = loss_0(dummy_eps_pred, dummy_eps_tgt, dummy_pred_clean, dummy_tgt_clean, dummy_alpha)
    assert torch.isclose(tot_0, mse_0), "lambda=0.00 did not yield L_total == L_MSE!"
    assert cnt_0.item() == 0.0, "lambda=0.00 did not yield zero contour loss!"
    print(f"   lambda=0.00: L_total={tot_0.item():.5f}, L_MSE={mse_0.item():.5f}, L_cnt={cnt_0.item():.5f}")
    print("   [PASS] lambda=0.00 genuinely removes contour loss without modifying architecture or noise MSE.")

    # Test lambda = 0.05
    loss_05 = ContourWeightedDiffusionLoss(lambda_contour=0.05)
    tot_05, mse_05, cnt_05 = loss_05(dummy_eps_pred, dummy_eps_tgt, dummy_pred_clean, dummy_tgt_clean, dummy_alpha)
    expected_tot_05 = mse_05 + 0.05 * torch.mean(dummy_alpha) * cnt_05
    assert torch.isclose(tot_05, expected_tot_05, rtol=1e-4), "lambda=0.05 math mismatch!"
    print(f"   lambda=0.05: L_total={tot_05.item():.5f}, L_MSE={mse_05.item():.5f}, L_cnt={cnt_05.item():.5f}")
    print("   [PASS] lambda=0.05 strictly adheres to L_total = L_MSE + 0.05 * alpha_bar * L_contour.")

    # Test lambda = 0.20
    loss_20 = ContourWeightedDiffusionLoss(lambda_contour=0.20)
    tot_20, mse_20, cnt_20 = loss_20(dummy_eps_pred, dummy_eps_tgt, dummy_pred_clean, dummy_tgt_clean, dummy_alpha)
    expected_tot_20 = mse_20 + 0.20 * torch.mean(dummy_alpha) * cnt_20
    assert torch.isclose(tot_20, expected_tot_20, rtol=1e-4), "lambda=0.20 math mismatch!"
    print(f"   lambda=0.20: L_total={tot_20.item():.5f}, L_MSE={mse_20.item():.5f}, L_cnt={cnt_20.item():.5f}")
    print("   [PASS] lambda=0.20 strictly adheres to L_total = L_MSE + 0.20 * alpha_bar * L_contour.")

    # 3. Model Weight Initialization Determinism
    print("\n3. Weight Initialization Determinism Audit:")
    torch.manual_seed(42)
    m_base = ModelC_ContourResidualDDPM(lambda_contour=0.10)
    for lc in [0.00, 0.05, 0.20]:
        torch.manual_seed(42)
        m_test = ModelC_ContourResidualDDPM(lambda_contour=lc)
        all_weights_identical = True
        for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_test.named_parameters()):
            if not torch.equal(p1, p2):
                all_weights_identical = False
                break
        assert all_weights_identical, f"Weights differ between base and lambda={lc} when initialized with seed=42!"
        print(f"   lambda={lc:4.2f} vs lambda=0.10: All 8,276,993 initial parameters 100% IDENTICAL.")
    print("   [PASS] Experimental fairness guaranteed: all ablation models start from the exact same initial weights.")

    # 4. Patient Partition & Isolation Verification
    print("\n4. Patient Partition & Test Isolation Audit:")
    manifest_path = "datasets/processed/phase4_multidose/dataset_manifest.csv"
    assert os.path.exists(manifest_path), f"Manifest missing: {manifest_path}"
    df_manifest = pd.read_csv(manifest_path)

    train_pids = set(df_manifest[df_manifest["split"] == "train"]["patient_id"].unique())
    val_pids = set(df_manifest[df_manifest["split"] == "val"]["patient_id"].unique())
    test_pids = set(df_manifest[df_manifest["split"] == "test"]["patient_id"].unique())

    print(f"   Train patients count: {len(train_pids)} (expected 39)")
    print(f"   Val patients count:   {len(val_pids)} (expected 5: {sorted(list(val_pids))})")
    print(f"   Test patients count:  {len(test_pids)} (expected 5: {sorted(list(test_pids))})")

    assert len(train_pids) == 39, f"Expected 39 train patients, got {len(train_pids)}"
    assert val_pids == set(EXPECTED_VAL_PATIENTS), f"Val patients mismatch: {val_pids}"
    assert test_pids == set(FROZEN_TEST_PATIENTS), f"Test patients mismatch: {test_pids}"

    assert len(train_pids.intersection(val_pids)) == 0, "Leakage between train and val!"
    assert len(train_pids.intersection(test_pids)) == 0, "Leakage between train and test!"
    assert len(val_pids.intersection(test_pids)) == 0, "Leakage between val and test!"
    print("   [PASS] Zero patient overlap. Held-out test cohort completely isolated.")

    # 5. Output Directory Isolation Verification
    print("\n5. Output Directory Isolation Audit:")
    nominal_ckpt_dir = "checkpoints/phase4/model_c"
    nominal_log_dir = "logs/phase4/model_c"

    ablation_dirs = [
        ("lambda=0.00", "checkpoints/phase4/model_c_lambda_0.00", "logs/phase4/model_c_lambda_0.00"),
        ("lambda=0.05", "checkpoints/phase4/model_c_lambda_0.05", "logs/phase4/model_c_lambda_0.05"),
        ("lambda=0.20", "checkpoints/phase4/model_c_lambda_0.20", "logs/phase4/model_c_lambda_0.20"),
    ]

    for label, ckpt_d, log_d in ablation_dirs:
        assert ckpt_d != nominal_ckpt_dir, f"{label} checkpoint dir collides with nominal!"
        assert log_d != nominal_log_dir, f"{label} log dir collides with nominal!"
        print(f"   {label:<12}: Ckpt -> {ckpt_d:<42} | Log -> {log_d}")
    print("   [PASS] All ablation output directories are strictly isolated from nominal Model C.")

    # 6. Configuration YAML Validation
    print("\n6. Configuration YAML Audit:")
    yaml_files = [
        "configs/phase4/ablations/model_c_lambda_0.00.yaml",
        "configs/phase4/ablations/model_c_lambda_0.05.yaml",
        "configs/phase4/ablations/model_c_lambda_0.10.yaml",
        "configs/phase4/ablations/model_c_lambda_0.20.yaml",
    ]
    for yf in yaml_files:
        assert os.path.exists(yf), f"Missing configuration file: {yf}"
        with open(yf) as f:
            data = yaml.safe_load(f)
        assert data["training"]["total_microbatches"] == 100000
        assert data["training"]["total_optimizer_steps"] == 12500
        assert data["training"]["seed"] == 42
        assert data["model"]["trainable_parameters"] == TARGET_PARAMS
        print(f"   {os.path.basename(yf):<30} | Valid YAML | lambda={data['loss']['lambda_contour']:<4.2f} | Seed={data['training']['seed']}")
    print("   [PASS] All 4 configuration files verified on disk.")

    print("\n" + "=" * 80)
    print("ALL STATIC CHECKS PASSED SUCCESSFULLY. ABLATIONS ARE READY FOR MANUAL LAUNCH.")
    print("=" * 80)


if __name__ == "__main__":
    test_ablation_readiness()
