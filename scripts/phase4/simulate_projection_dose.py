#!/usr/bin/env python3
"""
MedRestore Gen — Phase 4.0.1: Projection-Domain Dose Simulation Pilot
Script: scripts/phase4/simulate_projection_dose.py

Implements and validates a 2D parallel-beam Radon transform with Poisson
transmission noise simulation, adhering to Fiche 04 of Fiches_Projets_IA.pdf.

Pilot Scope:
- Exactly 3 TRAIN patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>)
- Exactly 3 axial slices per patient (depth fractions 0.25, 0.50, 0.75)
- 9 full-dose reference slices total
- 18 synthetic reconstructions (9 at 25% photon count, 9 at 10% photon count)
- Descriptive comparison against native clinical low-dose CT slices

STRICT RESTRICTIONS:
- Read-only on raw DICOMs and production shards.
- No model training or initialization.
- Outputs written strictly under reports/phase4_dose_simulation/
"""

import os
import sys
import yaml
import time
import numpy as np
import pandas as pd
import pydicom
from skimage.transform import radon, iradon
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
import matplotlib.pyplot as plt

CONFIG_PATH = "configs/phase4/dose_simulation.yaml"
OUTPUT_DIR = "reports/phase4_dose_simulation"
VIZ_DIR = os.path.join(OUTPUT_DIR, "pilot_visualizations")
os.makedirs(VIZ_DIR, exist_ok=True)

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def hu_to_linear_attenuation(hu, mu_water_mm=0.020):
    """Convert Hounsfield Units to linear attenuation coefficient mu (mm^-1)."""
    mu = mu_water_mm * (1.0 + hu / 1000.0)
    return np.clip(mu, 0.0, None)

def linear_attenuation_to_hu(mu, mu_water_mm=0.020):
    """Convert linear attenuation coefficient mu (mm^-1) back to Hounsfield Units."""
    return (mu / mu_water_mm - 1.0) * 1000.0

def clip_and_normalize(hu, hu_min=-1000.0, hu_max=1500.0):
    """Apply canonical MedRestore Gen HU clipping and [-1, 1] normalization."""
    clipped = np.clip(hu, hu_min, hu_max)
    normalized = 2.0 * ((clipped - hu_min) / (hu_max - hu_min)) - 1.0
    return clipped, normalized

def find_homogeneous_roi(hu_body, mask, size=20):
    """Find a 20x20 homogeneous patch within soft tissue to estimate local noise std."""
    soft_mask = (hu_body >= -100.0) & (hu_body <= 150.0) & mask
    h, w = hu_body.shape
    best_std = float("inf")
    best_roi = None
    
    # Grid search for patch with lowest standard deviation in full-dose
    for r in range(50, h - 50, 15):
        for c in range(50, w - 50, 15):
            sub_mask = soft_mask[r:r+size, c:c+size]
            if np.sum(sub_mask) >= (size * size * 0.90):
                patch = hu_body[r:r+size, c:c+size]
                patch_std = np.std(patch)
                if patch_std < best_std:
                    best_std = patch_std
                    best_roi = (r, c, size)
    return best_roi

def main():
    print("=" * 80)
    print("MedRestore Gen — Phase 4.0.1: Projection-Domain Dose Simulation Pilot")
    print("=" * 80)
    
    cfg = load_config()
    print(f"Loaded config from: {CONFIG_PATH}")
    
    manifest_path = "datasets/processed/phase3b/full_cohort_pairs_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    
    patients = cfg["pilot"]["patients"]
    depth_fractions = cfg["pilot"]["depth_fractions"]
    num_angles = cfg["geometry"]["num_angles"]
    fbp_filter = cfg["geometry"]["fbp_filter"]
    mu_water = cfg["attenuation"]["mu_water_mm"]
    I0_ref = cfg["noise_model"]["I0_reference"]
    dose_cfg = cfg["noise_model"]["dose_fractions"]
    calib_factor = cfg["calibration"]["noiseless_baseline_factor"]
    seed_base = cfg["reproducibility"]["random_seed"]
    
    theta = np.linspace(0.0, 180.0, num_angles, endpoint=False)
    
    # 1. Select the 9 pilot slices
    pilot_slices = []
    for pid in patients:
        pt_rows = manifest[manifest["patient_id"] == pid].sort_values("slice_index").reset_index(drop=True)
        n_slices = len(pt_rows)
        for df in depth_fractions:
            idx = int(round((n_slices - 1) * df))
            row = pt_rows.iloc[idx]
            pilot_slices.append({
                "patient_id": pid,
                "slice_index": row["slice_index"],
                "depth_fraction": df,
                "slice_position_mm": row["slice_position_mm"],
                "full_path": row["full_relative_path"],
                "low_path": row["low_relative_path"],
                "full_sop_uid": row["full_sop_uid"],
                "low_sop_uid": row["low_sop_uid"]
            })
    
    print(f"Selected {len(pilot_slices)} reference slices across {len(patients)} train patients.")
    
    metrics_records = []
    summary_plot_data = []
    
    start_time = time.time()
    
    for slice_idx, sinfo in enumerate(pilot_slices):
        pid = sinfo["patient_id"]
        s_idx = sinfo["slice_index"]
        z_pos = sinfo["slice_position_mm"]
        df_target = sinfo["depth_fraction"]
        
        print(f"\n[{slice_idx+1}/9] Processing Patient {pid} Slice {s_idx} (z={z_pos:.2f} mm, depth={df_target:.2f})...")
        
        # Load full-dose and native low-dose DICOMs
        f_ds = pydicom.dcmread(sinfo["full_path"])
        l_ds = pydicom.dcmread(sinfo["low_path"])
        
        f_raw = f_ds.pixel_array.astype(np.float64)
        l_raw = l_ds.pixel_array.astype(np.float64)
        f_hu = f_raw * float(f_ds.RescaleSlope) + float(f_ds.RescaleIntercept)
        l_hu = l_raw * float(l_ds.RescaleSlope) + float(l_ds.RescaleIntercept)
        dx = float(f_ds.PixelSpacing[0])
        
        # Patient body mask and soft tissue mask
        body_mask = f_hu > -900.0
        soft_mask = (f_hu >= -200.0) & (f_hu <= 200.0)
        
        # Locate homogeneous soft tissue ROI proxy for noise std
        homo_roi = find_homogeneous_roi(f_hu, body_mask, size=20)
        if homo_roi is not None:
            hr, hc, hs = homo_roi
            roi_slice = (slice(hr, hr+hs), slice(hc, hc+hs))
        else:
            roi_slice = None
        
        # Convert full-dose HU to linear attenuation
        mu = hu_to_linear_attenuation(f_hu, mu_water_mm=mu_water)
        
        # Forward projection (Radon)
        t_rad0 = time.time()
        sinogram = radon(mu, theta=theta, circle=False)
        # Dimensionless line integral
        p = sinogram * dx
        t_rad = time.time() - t_rad0
        
        # Step A: Noiseless baseline calibration reconstruction
        recon_mu_noiseless = iradon(sinogram, theta=theta, circle=False, filter_name=fbp_filter) * calib_factor
        recon_hu_noiseless = linear_attenuation_to_hu(recon_mu_noiseless, mu_water_mm=mu_water)
        recon_hu_noiseless_clip, recon_norm_noiseless = clip_and_normalize(recon_hu_noiseless)
        f_hu_clip, f_norm = clip_and_normalize(f_hu)
        l_hu_clip, l_norm = clip_and_normalize(l_hu)
        
        # Noiseless reconstruction metrics
        mae_noiseless_body = float(np.mean(np.abs(recon_hu_noiseless[body_mask] - f_hu[body_mask])))
        rmse_noiseless_body = float(np.sqrt(np.mean((recon_hu_noiseless[body_mask] - f_hu[body_mask])**2)))
        psnr_noiseless = float(compute_psnr(f_norm, recon_norm_noiseless, data_range=2.0))
        ssim_noiseless = float(compute_ssim(f_norm, recon_norm_noiseless, data_range=2.0))
        
        print(f"  Noiseless Radon->FBP (calibration): Body MAE={mae_noiseless_body:.2f} HU, PSNR={psnr_noiseless:.2f} dB, SSIM={ssim_noiseless:.4f}")
        
        # Evaluate Native Low-Dose baseline
        mae_nat_body = float(np.mean(np.abs(l_hu[body_mask] - f_hu[body_mask])))
        rmse_nat_body = float(np.sqrt(np.mean((l_hu[body_mask] - f_hu[body_mask])**2)))
        mae_nat_soft = float(np.mean(np.abs(l_hu[soft_mask] - f_hu[soft_mask])))
        psnr_nat = float(compute_psnr(f_norm, l_norm, data_range=2.0))
        ssim_nat = float(compute_ssim(f_norm, l_norm, data_range=2.0))
        std_nat_roi = float(np.std(l_hu[roi_slice])) if roi_slice else 0.0
        
        # Record Noiseless record
        metrics_records.append({
            "patient_id": pid,
            "slice_index": s_idx,
            "slice_position_mm": z_pos,
            "depth_fraction": df_target,
            "simulation_condition": "Noiseless_Radon_FBP",
            "dose_fraction": 1.0,
            "incident_photons_I0": float("inf"),
            "full_sop_uid": sinfo["full_sop_uid"],
            "mae_body_hu": mae_noiseless_body,
            "rmse_body_hu": rmse_noiseless_body,
            "mae_soft_hu": float(np.mean(np.abs(recon_hu_noiseless[soft_mask] - f_hu[soft_mask]))),
            "mae_full_fov_hu": float(np.mean(np.abs(recon_hu_noiseless - f_hu))),
            "psnr_db": psnr_noiseless,
            "ssim": ssim_noiseless,
            "roi_noise_std_hu": float(np.std(recon_hu_noiseless[roi_slice])) if roi_slice else 0.0,
            "diff_vs_native_low_mae_hu": float(np.mean(np.abs(recon_hu_noiseless[body_mask] - l_hu[body_mask]))),
            "runtime_sec": t_rad
        })
        
        # Record Native Low-Dose benchmark
        metrics_records.append({
            "patient_id": pid,
            "slice_index": s_idx,
            "slice_position_mm": z_pos,
            "depth_fraction": df_target,
            "simulation_condition": "Native_Clinical_LowDose",
            "dose_fraction": 1.0,  # Native acquisition
            "incident_photons_I0": 0.0,
            "full_sop_uid": sinfo["full_sop_uid"],
            "mae_body_hu": mae_nat_body,
            "rmse_body_hu": rmse_nat_body,
            "mae_soft_hu": mae_nat_soft,
            "mae_full_fov_hu": float(np.mean(np.abs(l_hu - f_hu))),
            "psnr_db": psnr_nat,
            "ssim": ssim_nat,
            "roi_noise_std_hu": std_nat_roi,
            "diff_vs_native_low_mae_hu": 0.0,
            "runtime_sec": 0.0
        })
        
        # Step B: Poisson simulations for 25% and 10%
        sim_results = {}
        for dkey, dval in dose_cfg.items():
            frac = dval["fraction"]
            I0 = dval["I0"]
            cond_name = dval["name"]
            
            # Deterministic RNG seed per slice and dose
            seed = seed_base + int(slice_idx * 100 + frac * 1000)
            rng = np.random.default_rng(seed)
            
            t0 = time.time()
            expected_counts = I0 * np.exp(-p)
            noisy_counts = rng.poisson(expected_counts)
            
            # Zero-count handling (photon starvation clamp)
            zero_count_pct = float(100.0 * np.sum(noisy_counts == 0) / noisy_counts.size)
            p_noisy = -np.log(np.maximum(noisy_counts, 1.0) / I0)
            
            # Reconstruction via FBP with calibration
            recon_mu_noisy = iradon(p_noisy / dx, theta=theta, circle=False, filter_name=fbp_filter) * calib_factor
            recon_hu_noisy = linear_attenuation_to_hu(recon_mu_noisy, mu_water_mm=mu_water)
            recon_hu_noisy_clip, recon_norm_noisy = clip_and_normalize(recon_hu_noisy)
            sim_time = time.time() - t0
            
            sim_results[frac] = recon_hu_noisy
            
            # Metrics vs Full-Dose Reference
            mae_body = float(np.mean(np.abs(recon_hu_noisy[body_mask] - f_hu[body_mask])))
            rmse_body = float(np.sqrt(np.mean((recon_hu_noisy[body_mask] - f_hu[body_mask])**2)))
            mae_soft = float(np.mean(np.abs(recon_hu_noisy[soft_mask] - f_hu[soft_mask])))
            mae_fov = float(np.mean(np.abs(recon_hu_noisy - f_hu)))
            psnr_val = float(compute_psnr(f_norm, recon_norm_noisy, data_range=2.0))
            ssim_val = float(compute_ssim(f_norm, recon_norm_noisy, data_range=2.0))
            std_roi = float(np.std(recon_hu_noisy[roi_slice])) if roi_slice else 0.0
            
            # Difference vs Native Low-Dose
            diff_vs_nat = float(np.mean(np.abs(recon_hu_noisy[body_mask] - l_hu[body_mask])))
            
            print(f"  {cond_name:16s} (frac={frac:.2f}, I0={I0:6.0f}): Body MAE={mae_body:6.2f} HU, RMSE={rmse_body:6.2f} HU, PSNR={psnr_val:5.2f} dB, SSIM={ssim_val:.4f}, ZeroCounts={zero_count_pct:.3f}%")
            
            metrics_records.append({
                "patient_id": pid,
                "slice_index": s_idx,
                "slice_position_mm": z_pos,
                "depth_fraction": df_target,
                "simulation_condition": cond_name,
                "dose_fraction": frac,
                "incident_photons_I0": I0,
                "full_sop_uid": sinfo["full_sop_uid"],
                "mae_body_hu": mae_body,
                "rmse_body_hu": rmse_body,
                "mae_soft_hu": mae_soft,
                "mae_full_fov_hu": mae_fov,
                "psnr_db": psnr_val,
                "ssim": ssim_val,
                "roi_noise_std_hu": std_roi,
                "diff_vs_native_low_mae_hu": diff_vs_nat,
                "runtime_sec": sim_time + t_rad
            })
            
        # Generate slice visualization figure
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        
        # Row 1: Images displayed in standard CT window [-160, 240] HU (soft tissue window)
        vmin_hu, vmax_hu = -160, 240
        im0 = axes[0, 0].imshow(f_hu, cmap="gray", vmin=vmin_hu, vmax=vmax_hu)
        axes[0, 0].set_title(f"Full-Dose Reference\n{pid} Slice {s_idx} (z={z_pos:.1f}mm)", fontsize=11)
        axes[0, 0].axis("off")
        
        axes[0, 1].imshow(l_hu, cmap="gray", vmin=vmin_hu, vmax=vmax_hu)
        axes[0, 1].set_title(f"Native Clinical Low-Dose\n(Body MAE: {mae_nat_body:.1f} HU)", fontsize=11)
        axes[0, 1].axis("off")
        
        axes[0, 2].imshow(sim_results[0.25], cmap="gray", vmin=vmin_hu, vmax=vmax_hu)
        axes[0, 2].set_title(f"Synthetic 25% Photon Count\n(Body MAE: {metrics_records[-2]['mae_body_hu']:.1f} HU)", fontsize=11)
        axes[0, 2].axis("off")
        
        axes[0, 3].imshow(sim_results[0.10], cmap="gray", vmin=vmin_hu, vmax=vmax_hu)
        axes[0, 3].set_title(f"Synthetic 10% Photon Count\n(Body MAE: {metrics_records[-1]['mae_body_hu']:.1f} HU)", fontsize=11)
        axes[0, 3].axis("off")
        
        # Row 2: Absolute Error Maps relative to Full-Dose Reference
        err_max = 300  # HU
        err_noiseless = np.abs(recon_hu_noiseless - f_hu)
        err_nat = np.abs(l_hu - f_hu)
        err_25 = np.abs(sim_results[0.25] - f_hu)
        err_10 = np.abs(sim_results[0.10] - f_hu)
        
        axes[1, 0].imshow(err_noiseless, cmap="hot", vmin=0, vmax=err_max)
        axes[1, 0].set_title(f"Noiseless FBP Error Map\n(Body MAE: {mae_noiseless_body:.1f} HU)", fontsize=11)
        axes[1, 0].axis("off")
        
        axes[1, 1].imshow(err_nat, cmap="hot", vmin=0, vmax=err_max)
        axes[1, 1].set_title(f"Native Low-Dose Error Map\n(Body MAE: {mae_nat_body:.1f} HU)", fontsize=11)
        axes[1, 1].axis("off")
        
        axes[1, 2].imshow(err_25, cmap="hot", vmin=0, vmax=err_max)
        axes[1, 2].set_title(f"Synthetic 25% Error Map\n(Body MAE: {metrics_records[-2]['mae_body_hu']:.1f} HU)", fontsize=11)
        axes[1, 2].axis("off")
        
        im_err = axes[1, 3].imshow(err_10, cmap="hot", vmin=0, vmax=err_max)
        axes[1, 3].set_title(f"Synthetic 10% Error Map\n(Body MAE: {metrics_records[-1]['mae_body_hu']:.1f} HU)", fontsize=11)
        axes[1, 3].axis("off")
        
        # Colorbar
        cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        fig.colorbar(im_err, cax=cbar_ax, label="Absolute HU Error |Recon - Full|")
        
        plt.suptitle(f"MedRestore Gen — Projection Dose Pilot: {pid} (Depth {df_target*100:.0f}%)", fontsize=14, y=0.98)
        fig_path = os.path.join(VIZ_DIR, f"{pid}_slice_{s_idx}_depth_{int(df_target*100)}pct.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        
        if df_target == 0.50:  # Save mid-chest slice for summary plot
            summary_plot_data.append({
                "patient_id": pid,
                "slice_idx": s_idx,
                "full": f_hu,
                "native": l_hu,
                "sim25": sim_results[0.25],
                "sim10": sim_results[0.10],
                "mae25": metrics_records[-2]["mae_body_hu"],
                "mae10": metrics_records[-1]["mae_body_hu"],
                "mae_nat": mae_nat_body
            })
            
    # 2. Save full pilot metrics CSV
    metrics_df = pd.DataFrame(metrics_records)
    metrics_csv_path = os.path.join(OUTPUT_DIR, "pilot_metrics.csv")
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"\nSaved pilot metrics to: {metrics_csv_path}")
    
    # 3. Generate Multi-Patient Mid-Chest Summary Comparison Figure
    if len(summary_plot_data) == 3:
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        for r_idx, sdata in enumerate(summary_plot_data):
            pid = sdata["patient_id"]
            axes[r_idx, 0].imshow(sdata["full"], cmap="gray", vmin=-160, vmax=240)
            axes[r_idx, 0].set_title(f"{pid} Mid-Chest: Full-Dose Reference", fontsize=11)
            axes[r_idx, 0].axis("off")
            
            axes[r_idx, 1].imshow(sdata["native"], cmap="gray", vmin=-160, vmax=240)
            axes[r_idx, 1].set_title(f"{pid} Native Low-Dose\n(MAE: {sdata['mae_nat']:.1f} HU)", fontsize=11)
            axes[r_idx, 1].axis("off")
            
            axes[r_idx, 2].imshow(sdata["sim25"], cmap="gray", vmin=-160, vmax=240)
            axes[r_idx, 2].set_title(f"{pid} Synthetic 25% Photons\n(MAE: {sdata['mae25']:.1f} HU)", fontsize=11)
            axes[r_idx, 2].axis("off")
            
            axes[r_idx, 3].imshow(sdata["sim10"], cmap="gray", vmin=-160, vmax=240)
            axes[r_idx, 3].set_title(f"{pid} Synthetic 10% Photons\n(MAE: {sdata['mae10']:.1f} HU)", fontsize=11)
            axes[r_idx, 3].axis("off")
            
        plt.suptitle("MedRestore Gen — Multi-Patient Projection-Domain Dose Simulation Summary (Mid-Chest)", fontsize=15, y=0.95)
        sum_fig_path = os.path.join(OUTPUT_DIR, "summary_pilot_comparison.png")
        plt.savefig(sum_fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved summary comparison figure to: {sum_fig_path}")

    # 4. Print aggregate summary table
    print("\n" + "=" * 80)
    print("PILOT EVALUATION SUMMARY ACROSS ALL 9 REFERENCE SLICES")
    print("=" * 80)
    agg_table = metrics_df.groupby("simulation_condition").agg({
        "mae_body_hu": ["mean", "std"],
        "rmse_body_hu": ["mean", "std"],
        "mae_soft_hu": ["mean", "std"],
        "psnr_db": ["mean", "std"],
        "ssim": ["mean", "std"],
        "diff_vs_native_low_mae_hu": ["mean", "std"],
        "runtime_sec": "mean"
    }).round(2)
    print(agg_table.to_string())
    print("=" * 80)
    print(f"Total execution elapsed time: {time.time() - start_time:.1f} seconds")
    print("Phase 4.0.1 Simulation Pilot Execution Complete.")

if __name__ == "__main__":
    main()
