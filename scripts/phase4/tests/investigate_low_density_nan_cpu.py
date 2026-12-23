"""
Investigates Low-Density MAE = NaN at microbatch 25k on CPU.
Inspects masks, keys in compute_hu_metrics, and recalculates exact metrics.
Strictly CPU execution: zero GPU allocation, zero interference with training.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_hu_metrics,
    compute_contour_metrics
)
from scripts.phase4.models.variants import ModelB_ConditionalResidualDDPM

def investigate():
    print("=" * 80)
    print("INVESTIGATING 25K MILESTONE 'LOW-DENSITY MAE = NaN' (CPU ONLY)")
    print("=" * 80)

    # 1. Load validation dataset
    val_dataset = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    rep_indices = [0, 20, 40, 60, 80] # The exact 5 slices used in train_model_b.py milestone evaluation

    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Auditing the 5 representative slices: {rep_indices}")

    slice_pixel_stats = []

    for idx in rep_indices:
        item = val_dataset[idx]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        f_norm = item["full"].squeeze().numpy() # (512, 512)
        n_norm = item["noisy"].squeeze().numpy() # (512, 512)

        # Check for NaN / Inf in dataset inputs
        f_nan = np.isnan(f_norm).sum()
        f_inf = np.isinf(f_norm).sum()
        n_nan = np.isnan(n_norm).sum()
        n_inf = np.isinf(n_norm).sum()

        f_hu = norm_to_hu(torch.from_numpy(f_norm)).numpy()
        n_hu = norm_to_hu(torch.from_numpy(n_norm)).numpy()

        body_mask = f_hu > -900.0
        low_density_mask = ~body_mask

        body_count = int(np.sum(body_mask))
        low_count  = int(np.sum(low_density_mask))
        total_px   = 512 * 512

        slice_pixel_stats.append({
            "slice_idx": idx,
            "patient_id": pid,
            "dose": dose,
            "total_pixels": total_px,
            "body_pixels": body_count,
            "body_pct": 100.0 * body_count / total_px,
            "low_density_pixels": low_count,
            "low_density_pct": 100.0 * low_count / total_px,
            "ref_nans": f_nan,
            "ref_infs": f_inf,
            "noisy_nans": n_nan,
            "noisy_infs": n_inf
        })

    df_px = pd.DataFrame(slice_pixel_stats)
    print("\n--- PIXEL COUNTS & DATA VALIDITY FOR 5 EVALUATION SLICES ---")
    print(df_px.to_string(index=False))

    # 2. Inspect compute_hu_metrics return dictionary
    print("\n--- INSPECTING compute_hu_metrics OUTPUT KEYS ---")
    sample_f = norm_to_hu(torch.from_numpy(val_dataset[0]["full"].squeeze().numpy())).numpy()
    sample_n = norm_to_hu(torch.from_numpy(val_dataset[0]["noisy"].squeeze().numpy())).numpy()
    body_mask_0 = sample_f > -900.0

    hu_result = compute_hu_metrics(sample_n, sample_f, body_mask=body_mask_0)
    print(f"Keys returned by compute_hu_metrics:\n  {list(hu_result.keys())}")
    print(f"Does 'mae_air_hu' exist in compute_hu_metrics? {'mae_air_hu' in hu_result}")
    print(f"Calling hu_result.get('mae_air_hu', float('nan')) returns: {hu_result.get('mae_air_hu', float('nan'))}")

    # 3. Load 25k checkpoint on CPU and run fast restoration on 5 slices to compute TRUE Low-Density MAE
    ckpt_path = "checkpoints/phase4/model_b/checkpoint_step_3125.pt"
    print(f"\n--- LOADING 25K CHECKPOINT ON CPU FOR TRUE METRIC RECALCULATION ---")
    model = ModelB_ConditionalResidualDDPM().to("cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print("Running DDIM 50-step restoration on CPU for the 5 slices...")
    recalc_results = []
    for idx in rep_indices:
        item = val_dataset[idx]
        f_t = item["full"].unsqueeze(0) # (1, 1, 512, 512)
        n_t = item["noisy"].unsqueeze(0) # (1, 1, 512, 512)
        d_t = item["dose_fraction"].unsqueeze(0)

        # DDIM 50 on CPU
        with torch.no_grad():
            restored = model.restore(n_t, d_t, num_steps=50, use_ddim=True)

        f_np = f_t.squeeze().numpy()
        n_np = n_t.squeeze().numpy()
        p_np = restored.squeeze().numpy()

        p_nan = int(np.isnan(p_np).sum())
        p_inf = int(np.isinf(p_np).sum())

        f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
        p_hu = norm_to_hu(torch.from_numpy(p_np)).numpy()

        body_mask = f_hu > -900.0
        low_mask  = ~body_mask

        # Metrics
        diff_hu = np.abs(p_hu - f_hu)
        sq_diff_hu = (p_hu - f_hu) ** 2

        mae_body = float(np.mean(diff_hu[body_mask]))
        rmse_body = float(np.sqrt(np.mean(sq_diff_hu[body_mask])))
        mae_low   = float(np.mean(diff_hu[low_mask]))
        rmse_low  = float(np.sqrt(np.mean(sq_diff_hu[low_mask])))

        fid = compute_fidelity_metrics(p_np, f_np, body_mask=body_mask)
        cnt = compute_contour_metrics(torch.from_numpy(p_np), torch.from_numpy(f_np))

        recalc_results.append({
            "slice_idx": idx,
            "patient_id": item["patient_id"],
            "dose": item["dose_condition"],
            "body_psnr": fid["psnr_body_db"],
            "body_ssim": fid["ssim_body"],
            "body_mae_hu": mae_body,
            "body_rmse_hu": rmse_body,
            "low_density_mae_hu": mae_low,
            "low_density_rmse_hu": rmse_low,
            "contour_mae": cnt["mae_gradient"],
            "restored_nans": p_nan,
            "restored_infs": p_inf
        })
        print(f"  Slice {idx:2d} ({item['patient_id']}): Body MAE={mae_body:.1f} HU, Low-Density MAE={mae_low:.1f} HU, NaNs={p_nan}")

    df_recalc = pd.DataFrame(recalc_results)
    print("\n--- RECALCULATED 25K MILESTONE METRICS (WITH TRUE LOW-DENSITY MAE) ---")
    print(df_recalc.to_string(index=False))

    print("\nAverage Across 5 Validation Slices:")
    print(f"  Body PSNR:        {df_recalc['body_psnr'].mean():.2f} dB")
    print(f"  Body SSIM:        {df_recalc['body_ssim'].mean():.3f}")
    print(f"  Body MAE:         {df_recalc['body_mae_hu'].mean():.1f} HU")
    print(f"  Body RMSE:        {df_recalc['body_rmse_hu'].mean():.1f} HU")
    print(f"  TRUE Low-Density MAE: {df_recalc['low_density_mae_hu'].mean():.1f} HU")
    print(f"  Contour MAE:      {df_recalc['contour_mae'].mean():.4f}")
    print(f"  Total NaNs across all restored slices: {df_recalc['restored_nans'].sum()}")

if __name__ == "__main__":
    investigate()
