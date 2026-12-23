"""
MedRestore Gen — Phase 4.4.3: Reproducible Deterministic Validation Loss Audit
Script: scripts/phase4/analysis/reproducible_val_loss_audit.py

Investigates validation noise MSE across checkpoints (25k, 50k, 75k, 100k):
- Evaluates with fixed seeds and identical timesteps / noise tensors across all checkpoints.
- Measures deterministic MSE on:
    1. Stratified fixed timesteps (t in [50, 250, 500, 750, 950])
    2. Deterministic full-slice validation inputs
"""

import os
import sys
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelB_ConditionalResidualDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset

CKPT_DIR = "checkpoints/phase4/model_b"

def run_audit():
    print("=" * 80)
    print("PHASE 4.4.3: REPRODUCIBLE DETERMINISTIC VALIDATION LOSS AUDIT")
    print("=" * 80)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load full-slice validation dataset (50 reference slices x 2 doses = 100 samples)
    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    n_samples = len(val_ds)
    print(f"Validation cohort: {n_samples} samples across 5 patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>)")

    checkpoints = {
        "25k (Step 3125)": os.path.join(CKPT_DIR, "checkpoint_step_3125.pt"),
        "50k (Step 6250)": os.path.join(CKPT_DIR, "checkpoint_step_6250.pt"),
        "75k (Step 9375)": os.path.join(CKPT_DIR, "checkpoint_step_9375.pt"),
        "100k (Step 12500)": os.path.join(CKPT_DIR, "checkpoint_step_12500.pt")
    }

    # Fixed deterministic timesteps for stratified noise MSE
    timesteps_to_test = [50, 250, 500, 750, 950]

    # Pre-generate deterministic noise tensors and residuals for all 100 validation slices
    print("Pre-generating deterministic validation noise tensors...")
    torch.manual_seed(42)
    cached_batches = []
    for i in range(n_samples):
        item = val_ds[i]
        f = item["full"].unsqueeze(0).to(device) # (1, 1, 512, 512)
        y = item["noisy"].unsqueeze(0).to(device) # (1, 1, 512, 512)
        d = item["dose_fraction"].unsqueeze(0).to(device)
        r0 = f - y
        cached_batches.append({
            "idx": i,
            "patient_id": item["patient_id"],
            "dose": item["dose_condition"],
            "f": f,
            "y": y,
            "d": d,
            "r0": r0,
            "noise": torch.randn_like(r0) # fixed deterministic noise
        })

    model = ModelB_ConditionalResidualDDPM().to(device)
    model.eval()

    results = []
    for ckpt_name, ckpt_path in checkpoints.items():
        print(f"\nEvaluating Checkpoint: {ckpt_name}...")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

        # 1. Stratified MSE across timesteps
        t_mses = {t: [] for t in timesteps_to_test}

        # 2. Pseudo-random fixed sequence (seed 42)
        torch.manual_seed(42)
        fixed_seq_mses = []

        with torch.no_grad():
            for b in cached_batches:
                r0 = b["r0"]
                y = b["y"]
                d = b["d"]
                eps = b["noise"]

                # Stratified
                for t_val in timesteps_to_test:
                    t_tensor = torch.tensor([t_val], device=device, dtype=torch.long)
                    r_t, _ = model.diffusion.q_sample(r0, t_tensor, eps)
                    model_in = torch.cat([r_t, y], dim=1)
                    eps_pred = model.unet(model_in, t_tensor, d)
                    loss = torch.nn.functional.mse_loss(eps_pred, eps).item()
                    t_mses[t_val].append(loss)

                # Fixed pseudo-random sequence
                t_rand = torch.randint(0, model.diffusion.num_timesteps, (1,), device=device, dtype=torch.long)
                r_trand, _ = model.diffusion.q_sample(r0, t_rand, eps)
                model_in_rand = torch.cat([r_trand, y], dim=1)
                eps_pred_rand = model.unet(model_in_rand, t_rand, d)
                loss_rand = torch.nn.functional.mse_loss(eps_pred_rand, eps).item()
                fixed_seq_mses.append(loss_rand)

        row = {
            "checkpoint": ckpt_name,
            "logged_val_noise_mse": ckpt.get("val_loss"),
            "deterministic_random_mse": float(np.mean(fixed_seq_mses)),
            "mse_t50": float(np.mean(t_mses[50])),
            "mse_t250": float(np.mean(t_mses[250])),
            "mse_t500": float(np.mean(t_mses[500])),
            "mse_t750": float(np.mean(t_mses[750])),
            "mse_t950": float(np.mean(t_mses[950])),
            "mean_stratified_mse": float(np.mean([np.mean(t_mses[t]) for t in timesteps_to_test]))
        }
        results.append(row)
        print(f"  Logged Training Val MSE:     {row['logged_val_noise_mse']:.5f}")
        print(f"  Deterministic Fixed-Seq MSE: {row['deterministic_random_mse']:.5f}")
        print(f"  Mean Stratified MSE:         {row['mean_stratified_mse']:.5f} (t50: {row['mse_t50']:.4f}, t500: {row['mse_t500']:.4f}, t950: {row['mse_t950']:.4f})")

    df_res = pd.DataFrame(results)
    out_csv = "logs/phase4/model_b/deterministic_val_loss_audit.csv"
    df_res.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print("DETERMINISTIC VALIDATION MSE SUMMARY TABLE:")
    print(df_res[["checkpoint", "logged_val_noise_mse", "deterministic_random_mse", "mean_stratified_mse", "mse_t50", "mse_t500", "mse_t950"]].to_string(index=False))
    print("=" * 80)
    print(f"Saved to: {out_csv}")

if __name__ == "__main__":
    run_audit()
