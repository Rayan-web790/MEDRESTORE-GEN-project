"""
MedRestore Gen — Phase 4.6.4: Unified Model C Contour-Weight Ablation Evaluation
Script: scripts/phase4/analysis/evaluate_ablation_contour.py

Evaluates all 8 checkpoint snapshots (4 lambda variants × best + final) on the
100-sample frozen validation cohort (5 patients: <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>).

Outputs:
  logs/phase4/ablation_contour_evaluation/
    per_sample_metrics.csv        — 800 rows (8 checkpoints × 100 samples)
    per_patient_metrics.csv       — 40 rows  (8 checkpoints × 5 patients)
    dose_specific_metrics.csv     — 16 rows  (8 checkpoints × 2 doses)
    aggregate_comparison.csv      — 8 rows   (1 per checkpoint, mean ± std)
    checkpoint_metadata.csv       — 8 rows   with SHA-256, lambda, snapshot, path
  reports/phase4_model_development/visualizations/ablation_contour_evaluation/
    comparison_grid_*.png         — side-by-side comparison grids
    error_map_*.png               — absolute error maps per variant
    contour_map_*.png             — Sobel gradient magnitude maps per variant

Protocol:
  - DDIM 50-step inference, eta=0 (deterministic)
  - torch.manual_seed(42 + sample_idx) per sample across all checkpoints
  - Body mask: f_hu > -900.0 (reference full-dose HU)
  - Low-density mask: ~body_mask (target_hu <= -900 HU)
  - Contour MAE: compute_contour_metrics(pred_norm, ref_norm)["mae_gradient"]
  - Fixed edge_threshold=0.15, tolerance_px=2 (not tunable per variant)
  - FP32 precision throughout
  - SHA-256 verification of all 8 checkpoints before inference
  - Test-patient guard: <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> must be absent

Constraints:
  - DO NOT access test set
  - DO NOT modify checkpoints or manifests
  - DO NOT retrain or fine-tune models
  - DO NOT overwrite prior evaluation results
"""

import os
import sys
import time
import hashlib
import argparse
import warnings

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import sobel as scipy_sobel

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.metrics import (
    compute_fidelity_metrics,
    compute_contour_metrics
)

# ---------------------------------------------------------------------------
# CHECKPOINT REGISTRY — 8 snapshots (4 lambda × best + final)
# ---------------------------------------------------------------------------
# Known SHA-256 hashes (verified during Phase 4.6.1-4.6.3 post-training audits)
KNOWN_HASHES = {
    "lambda_0.00_best":  "2c9500ebd289587f0663595516917b5eae65c62a556bf549058460b0485a6236",
    "lambda_0.00_final": "216a1a9819c4b092e605df2fc2626d8b8e49e43d92ed875a429627649b088211",
    "lambda_0.05_best":  "97254fc07152cbc9da5bc761634e61a89cef59f14e8e5d7e072f8cbe5d027f59",
    "lambda_0.05_final": "fd66932ae7ae597fb5bf4f889f55aa9aec021f2559878e037c5d2c33f1bc26c8",
    "lambda_0.10_best":  "64a2306d1f0a5a67e85e072c8db5d93f06a0c8b4dab2a9db536a5227194fa319",
    "lambda_0.10_final": "90fab8330d4312ed2fa982ea2299b38e6f6bf0e85c3f3ed653d9fe7c0f810c91",
    "lambda_0.20_best":  "4c722d0e301708f6aa837ad795aa73d3bffd329cd5b73052fa08f1aa6d452986",
    "lambda_0.20_final": "918c0bd08b74a15e4a9e4b3ba4396ab8f93b6f2864cecd44ada557727e27c4da",
}

CHECKPOINTS = [
    # (checkpoint_id, lambda_val, snapshot, label_short, label_long, ckpt_path)
    ("lambda_0.00_best",  0.00, "best",  "λ=0.00 Best",  "Model C (λ=0.00) Best  [100k/step 12500]",
     "checkpoints/phase4/model_c_lambda_0.00/best_checkpoint.pt"),
    ("lambda_0.00_final", 0.00, "final", "λ=0.00 Final", "Model C (λ=0.00) Final [100k/step 12500]",
     "checkpoints/phase4/model_c_lambda_0.00/checkpoint_step_12500.pt"),
    ("lambda_0.05_best",  0.05, "best",  "λ=0.05 Best",  "Model C (λ=0.05) Best  [90k/step 11250]",
     "checkpoints/phase4/model_c_lambda_0.05/best_checkpoint.pt"),
    ("lambda_0.05_final", 0.05, "final", "λ=0.05 Final", "Model C (λ=0.05) Final [100k/step 12500]",
     "checkpoints/phase4/model_c_lambda_0.05/checkpoint_step_12500.pt"),
    ("lambda_0.10_best",  0.10, "best",  "λ=0.10 Best",  "Model C (λ=0.10) Best  [90k/step 11250] (Nominal)",
     "checkpoints/phase4/model_c/best_checkpoint.pt"),
    ("lambda_0.10_final", 0.10, "final", "λ=0.10 Final", "Model C (λ=0.10) Final [100k/step 12500] (Nominal)",
     "checkpoints/phase4/model_c/checkpoint_step_12500.pt"),
    ("lambda_0.20_best",  0.20, "best",  "λ=0.20 Best",  "Model C (λ=0.20) Best  [90k/step 11250]",
     "checkpoints/phase4/model_c_lambda_0.20/best_checkpoint.pt"),
    ("lambda_0.20_final", 0.20, "final", "λ=0.20 Final", "Model C (λ=0.20) Final [100k/step 12500]",
     "checkpoints/phase4/model_c_lambda_0.20/checkpoint_step_12500.pt"),
]

# ---------------------------------------------------------------------------
# PATIENT GUARDS
# ---------------------------------------------------------------------------
VAL_PATIENTS   = {"<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"}
TEST_PATIENTS  = {"<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"}  # ZERO access

# ---------------------------------------------------------------------------
# OUTPUT DIRECTORIES
# ---------------------------------------------------------------------------
OUT_DIR  = "logs/phase4/ablation_contour_evaluation"
VIS_DIR  = "reports/phase4_model_development/visualizations/ablation_contour_evaluation"

# Lambda color palette for consistent plotting
LAMBDA_COLORS = {0.00: "#2196F3", 0.05: "#4CAF50", 0.10: "#FF9800", 0.20: "#F44336"}
LAMBDA_LINESTYLES = {0.00: "-", 0.05: "--", 0.10: "-.", 0.20: ":"}


# ---------------------------------------------------------------------------
# SHA-256 HASH VERIFICATION
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_checkpoints() -> list:
    """Verify existence and SHA-256 of all 8 checkpoints. Returns metadata list."""
    print("\n" + "=" * 75)
    print("SHA-256 CHECKPOINT VERIFICATION (8 snapshots)")
    print("=" * 75)
    metadata_rows = []
    all_pass = True
    for (ckpt_id, lam, snap, label_s, label_l, ckpt_path) in CHECKPOINTS:
        row = {
            "checkpoint_id": ckpt_id,
            "lambda_contour": lam,
            "snapshot": snap,
            "label": label_s,
            "path": ckpt_path,
            "exists": False,
            "file_size_bytes": None,
            "sha256": None,
            "hash_match": None,
        }
        if not os.path.exists(ckpt_path):
            print(f"  [MISSING] {ckpt_id}: {ckpt_path}")
            all_pass = False
            metadata_rows.append(row)
            continue
        size = os.path.getsize(ckpt_path)
        digest = sha256_file(ckpt_path)
        expected = KNOWN_HASHES.get(ckpt_id, "")
        match = (digest == expected)
        row["exists"] = True
        row["file_size_bytes"] = size
        row["sha256"] = digest
        row["hash_match"] = match
        status = "OK" if match else "HASH MISMATCH"
        print(f"  [{status}] {ckpt_id}: {size/1e6:.1f} MB | {digest[:16]}...")
        if not match:
            print(f"           Expected: {expected}")
            print(f"           Got:      {digest}")
            all_pass = False
        metadata_rows.append(row)
    if not all_pass:
        raise RuntimeError("One or more checkpoint verifications FAILED. Aborting evaluation.")
    print("  All 8 checkpoints verified PASS.\n")
    return metadata_rows


# ---------------------------------------------------------------------------
# DATASET GUARD
# ---------------------------------------------------------------------------
def verify_dataset_split(val_ds) -> None:
    """Assert validation cohort: 100 samples, correct val patients, zero test patients."""
    n = len(val_ds)
    patient_set = set()
    for i in range(n):
        pid = val_ds[i]["patient_id"]
        patient_set.add(pid)
        if pid in TEST_PATIENTS:
            raise RuntimeError(
                f"TEST PATIENT DETECTED in validation dataset at sample {i}: {pid}. ABORTING."
            )
    missing_val = VAL_PATIENTS - patient_set
    if missing_val:
        raise RuntimeError(f"Missing expected val patients: {missing_val}")
    unexpected = patient_set - VAL_PATIENTS
    if unexpected:
        raise RuntimeError(f"Unexpected patients in val set: {unexpected}")
    if n != 100:
        raise RuntimeError(f"Expected 100 val samples, got {n}.")
    print(f"  Dataset guard PASS: {n} samples, patients: {sorted(patient_set)}")


# ---------------------------------------------------------------------------
# SINGLE-CHECKPOINT EVALUATION
# ---------------------------------------------------------------------------
def evaluate_one_checkpoint(ckpt_id, lam, snap, label_s, label_l, ckpt_path, val_ds, device):
    print(f"\n{'='*75}")
    print(f"EVALUATING: {label_l}")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"{'='*75}")

    model = ModelC_ContourResidualDDPM(lambda_contour=lam).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Verify parameter count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params != 8_276_993:
        warnings.warn(f"[WARN] Expected 8,276,993 params, got {n_params}")
    else:
        print(f"  Trainable parameters: {n_params:,} ✓")

    n_samples = len(val_ds)
    records = []
    wall_start = time.time()

    for i in range(n_samples):
        item = val_ds[i]
        pid   = item["patient_id"]
        dose  = item["dose_condition"]
        d_frac = float(item["dose_fraction"].item())

        f_t = item["full"].unsqueeze(0).to(device)         # (1,1,H,W) normalized
        n_t = item["noisy"].unsqueeze(0).to(device)
        d_t = item["dose_fraction"].unsqueeze(0).to(device)

        # Deterministic per-sample seed — identical across all 8 checkpoints
        torch.manual_seed(42 + i)
        np.random.seed(42 + i)
        if device.type == "cuda":
            torch.cuda.manual_seed(42 + i)
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            restored = model.restore(n_t, d_t, num_steps=50, use_ddim=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        infer_time = t1 - t0

        # Squeeze to (H, W) numpy
        f_np = f_t.squeeze().cpu().numpy()      # normalized [-1,1]
        n_np = n_t.squeeze().cpu().numpy()
        p_np = restored.squeeze().cpu().numpy()

        # Convert to HU
        f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
        n_hu = norm_to_hu(torch.from_numpy(n_np)).numpy()
        p_hu = norm_to_hu(torch.from_numpy(p_np)).numpy()

        # Masks
        total_px = f_hu.size
        body_mask = f_hu > -900.0
        low_mask  = ~body_mask
        body_px   = int(np.sum(body_mask))
        low_px    = int(np.sum(low_mask))

        # Fidelity metrics (PSNR, SSIM on normalized arrays)
        fid = compute_fidelity_metrics(p_np, f_np, body_mask=body_mask)

        # HU metrics
        diff    = np.abs(p_hu - f_hu)
        sq_diff = (p_hu - f_hu) ** 2

        mae_global       = float(np.mean(diff))
        rmse_global      = float(np.sqrt(np.mean(sq_diff)))
        mae_body         = float(np.mean(diff[body_mask])) if np.any(body_mask) else np.nan
        rmse_body        = float(np.sqrt(np.mean(sq_diff[body_mask]))) if np.any(body_mask) else np.nan
        mae_low_density  = float(np.mean(diff[low_mask]))  if np.any(low_mask)  else np.nan
        rmse_low_density = float(np.sqrt(np.mean(sq_diff[low_mask])))  if np.any(low_mask) else np.nan

        # Degraded input baseline (for improvement verification)
        diff_n = np.abs(n_hu - f_hu)
        mae_body_degraded       = float(np.mean(diff_n[body_mask])) if np.any(body_mask) else np.nan
        mae_low_density_degraded= float(np.mean(diff_n[low_mask]))  if np.any(low_mask)  else np.nan

        # Contour metrics — FIXED thresholds, same across all checkpoints
        cnt = compute_contour_metrics(
            torch.from_numpy(p_np), torch.from_numpy(f_np),
            tolerance_px=2, edge_threshold=0.15
        )

        # NaN/Inf check on restored output
        p_nans = int(np.isnan(p_np).sum())
        p_infs = int(np.isinf(p_np).sum())

        records.append({
            "checkpoint_id":               ckpt_id,
            "lambda_contour":              lam,
            "snapshot":                    snap,
            "label":                       label_s,
            "patient_id":                  pid,
            "dose_condition":              dose,
            "dose_fraction":               d_frac,
            "sample_idx":                  i,
            "total_pixels":                total_px,
            "body_pixels":                 body_px,
            "body_pixel_pct":              100.0 * body_px / total_px,
            "low_density_pixels":          low_px,
            "low_density_pixel_pct":       100.0 * low_px / total_px,
            "psnr_global_db":              fid["psnr_global_db"],
            "psnr_body_db":                fid["psnr_body_db"],
            "ssim_global":                 fid["ssim_global"],
            "ssim_body":                   fid["ssim_body"],
            "mae_global_hu":               mae_global,
            "rmse_global_hu":              rmse_global,
            "mae_body_hu":                 mae_body,
            "rmse_body_hu":                rmse_body,
            "mae_low_density_hu":          mae_low_density,
            "rmse_low_density_hu":         rmse_low_density,
            "mae_body_hu_degraded":        mae_body_degraded,
            "mae_low_density_hu_degraded": mae_low_density_degraded,
            "contour_mae":                 cnt["mae_gradient"],
            "false_contour_rate":          cnt["false_contour_rate"],
            "inference_time_sec":          infer_time,
            "restored_nans":               p_nans,
            "restored_infs":               p_infs,
        })

        if (i + 1) % 20 == 0 or (i + 1) == n_samples:
            elapsed = time.time() - wall_start
            print(
                f"  [{i+1:3d}/{n_samples}] {pid} {dose:14s} | "
                f"Body PSNR: {fid['psnr_body_db']:.2f}dB | "
                f"Body MAE: {mae_body:.1f}HU | "
                f"Low-Density MAE: {mae_low_density:.1f}HU | "
                f"Contour MAE: {cnt['mae_gradient']:.4f} | "
                f"Infer: {infer_time:.2f}s | Elapsed: {elapsed:.0f}s"
            )

    total_elapsed = time.time() - wall_start
    print(f"  Checkpoint evaluation complete: {n_samples} samples in {total_elapsed:.1f}s "
          f"({total_elapsed/n_samples:.2f}s/sample)")
    return records


# ---------------------------------------------------------------------------
# AGGREGATE STATISTICS
# ---------------------------------------------------------------------------
METRIC_COLS = [
    "psnr_global_db", "psnr_body_db", "ssim_global", "ssim_body",
    "mae_global_hu", "rmse_global_hu", "mae_body_hu", "rmse_body_hu",
    "mae_low_density_hu", "rmse_low_density_hu",
    "contour_mae", "false_contour_rate", "inference_time_sec",
]


def build_aggregate_comparison(df_all: pd.DataFrame) -> pd.DataFrame:
    """One row per checkpoint with mean ± std across all 100 samples."""
    rows = []
    for ckpt_id, grp in df_all.groupby("checkpoint_id", sort=False):
        row = {
            "checkpoint_id":   ckpt_id,
            "lambda_contour":  grp["lambda_contour"].iloc[0],
            "snapshot":        grp["snapshot"].iloc[0],
            "label":           grp["label"].iloc[0],
            "n_samples":       len(grp),
        }
        for col in METRIC_COLS:
            if col in grp.columns:
                row[f"{col}_mean"] = grp[col].mean()
                row[f"{col}_std"]  = grp[col].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def build_per_patient(df_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ckpt_id, pid), grp in df_all.groupby(["checkpoint_id", "patient_id"], sort=False):
        row = {
            "checkpoint_id":  ckpt_id,
            "lambda_contour": grp["lambda_contour"].iloc[0],
            "snapshot":       grp["snapshot"].iloc[0],
            "label":          grp["label"].iloc[0],
            "patient_id":     pid,
            "n_samples":      len(grp),
        }
        for col in METRIC_COLS:
            if col in grp.columns:
                row[f"{col}_mean"] = grp[col].mean()
                row[f"{col}_std"]  = grp[col].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def build_dose_specific(df_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ckpt_id, dose), grp in df_all.groupby(["checkpoint_id", "dose_condition"], sort=False):
        row = {
            "checkpoint_id":  ckpt_id,
            "lambda_contour": grp["lambda_contour"].iloc[0],
            "snapshot":       grp["snapshot"].iloc[0],
            "label":          grp["label"].iloc[0],
            "dose_condition": dose,
            "n_samples":      len(grp),
        }
        for col in METRIC_COLS:
            if col in grp.columns:
                row[f"{col}_mean"] = grp[col].mean()
                row[f"{col}_std"]  = grp[col].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLUSTERED BOOTSTRAP (patient-level, B=1000)
# ---------------------------------------------------------------------------
BOOTSTRAP_B = 1000

def clustered_bootstrap_ci(df: pd.DataFrame, metric: str, n_boot: int = BOOTSTRAP_B,
                            ci: float = 0.95, seed: int = 0) -> tuple:
    """
    Bootstrap CI for the population mean, resampling at the patient level (N=5).
    Returns (lower, upper) for the given CI level.
    """
    rng = np.random.default_rng(seed)
    patients = df["patient_id"].unique()
    patient_means = {p: df.loc[df["patient_id"] == p, metric].mean() for p in patients}
    # Grand mean
    boot_means = []
    for _ in range(n_boot):
        sampled_patients = rng.choice(patients, size=len(patients), replace=True)
        boot_means.append(np.mean([patient_means[p] for p in sampled_patients]))
    alpha = (1.0 - ci) / 2.0
    lower = np.percentile(boot_means, 100 * alpha)
    upper = np.percentile(boot_means, 100 * (1 - alpha))
    return float(lower), float(upper)


def build_bootstrap_table(df_all: pd.DataFrame, metrics=None, n_boot=BOOTSTRAP_B) -> pd.DataFrame:
    """95% patient-clustered bootstrap CIs for each checkpoint × metric."""
    if metrics is None:
        metrics = ["psnr_body_db", "mae_body_hu", "mae_low_density_hu", "contour_mae",
                   "ssim_body", "rmse_body_hu"]
    rows = []
    ckpt_ids = list(df_all["checkpoint_id"].unique())
    # Preserve insertion order
    seen = set()
    ordered_ids = []
    for cid in df_all["checkpoint_id"]:
        if cid not in seen:
            seen.add(cid)
            ordered_ids.append(cid)
    for ckpt_id in ordered_ids:
        grp = df_all[df_all["checkpoint_id"] == ckpt_id].copy()
        row = {
            "checkpoint_id":  ckpt_id,
            "lambda_contour": grp["lambda_contour"].iloc[0],
            "snapshot":       grp["snapshot"].iloc[0],
            "label":          grp["label"].iloc[0],
            "n_samples":      len(grp),
        }
        for m in metrics:
            if m not in grp.columns:
                continue
            lo, hi = clustered_bootstrap_ci(grp, m, n_boot=n_boot)
            row[f"{m}_mean"] = grp[m].mean()
            row[f"{m}_ci95_lo"] = lo
            row[f"{m}_ci95_hi"] = hi
            row[f"{m}_ci95_width"] = hi - lo
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# VISUALIZATIONS
# ---------------------------------------------------------------------------
def _get_sobel_magnitude(arr_np: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude of a 2D array."""
    sx = scipy_sobel(arr_np, axis=0)
    sy = scipy_sobel(arr_np, axis=1)
    return np.sqrt(sx**2 + sy**2)


def generate_comparison_grids(df_all: pd.DataFrame, val_ds, device, vis_dir: str,
                               final_checkpoint_specs: list, n_representative: int = 2):
    """
    For each of the 5 val patients × 2 dose conditions, pick representative slices
    (best and worst body PSNR for λ=0.10 final, covering both doses) and generate:
      - Side-by-side: Ref | Degraded | λ=0.00 | λ=0.05 | λ=0.10 | λ=0.20
      - Absolute error maps per variant
      - Sobel gradient magnitude maps per variant

    Uses the FINAL 100k checkpoints for visualization (primary comparison).
    """
    os.makedirs(vis_dir, exist_ok=True)

    # Build restored-image cache for each sample_idx × checkpoint
    # We only cache the 4 final checkpoints for visualization
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS (final 100k checkpoints)")
    print("="*60)

    # Load all 4 final checkpoints once
    final_specs = [(s[0], s[1], s[5]) for s in final_checkpoint_specs]  # (ckpt_id, lam, path)
    models = {}
    for ckpt_id, lam, path in final_specs:
        m = ModelC_ContourResidualDDPM(lambda_contour=lam).to(device)
        ckpt = torch.load(path, map_location=device, weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models[ckpt_id] = (m, lam)
    print(f"  Loaded {len(models)} final-checkpoint models for visualization.")

    # Identify representative sample indices: for each patient × dose, pick 1 best + 1 worst
    # by body PSNR of lambda=0.10 final
    ref_ckpt = "lambda_0.10_final"
    df_ref = df_all[(df_all["checkpoint_id"] == ref_ckpt)].copy()

    selected_indices = []
    for pid in sorted(VAL_PATIENTS):
        for dose in ["sim_dose_10pct", "sim_dose_25pct"]:
            sub = df_ref[(df_ref["patient_id"] == pid) & (df_ref["dose_condition"] == dose)]
            if len(sub) == 0:
                continue
            # Best and worst by body PSNR
            best_i  = sub["sample_idx"].iloc[sub["psnr_body_db"].values.argmax()]
            worst_i = sub["sample_idx"].iloc[sub["psnr_body_db"].values.argmin()]
            selected_indices.append((pid, dose, int(best_i),  "best"))
            selected_indices.append((pid, dose, int(worst_i), "worst"))

    print(f"  Generating grids for {len(selected_indices)} selected samples...")

    lambda_order = [0.00, 0.05, 0.10, 0.20]
    final_id_by_lam = {
        0.00: "lambda_0.00_final",
        0.05: "lambda_0.05_final",
        0.10: "lambda_0.10_final",
        0.20: "lambda_0.20_final",
    }
    lam_labels = ["λ=0.00", "λ=0.05", "λ=0.10\n(Nominal)", "λ=0.20"]

    for (pid, dose, sample_i, case_type) in selected_indices:
        item    = val_ds[sample_i]
        f_t     = item["full"].unsqueeze(0).to(device)
        n_t     = item["noisy"].unsqueeze(0).to(device)
        d_t     = item["dose_fraction"].unsqueeze(0).to(device)

        f_np    = f_t.squeeze().cpu().numpy()
        n_np    = n_t.squeeze().cpu().numpy()
        f_hu    = norm_to_hu(torch.from_numpy(f_np)).numpy()
        n_hu    = norm_to_hu(torch.from_numpy(n_np)).numpy()

        restorations = {}   # lam -> (p_np, p_hu)
        for lam in lambda_order:
            cid = final_id_by_lam[lam]
            m, _ = models[cid]
            torch.manual_seed(42 + sample_i)
            np.random.seed(42 + sample_i)
            if device.type == "cuda":
                torch.cuda.manual_seed(42 + sample_i)
            with torch.no_grad():
                p_t = m.restore(n_t, d_t, num_steps=50, use_ddim=True)
            p_np = p_t.squeeze().cpu().numpy()
            p_hu = norm_to_hu(torch.from_numpy(p_np)).numpy()
            restorations[lam] = (p_np, p_hu)

        body_mask = f_hu > -900.0

        # ---- Panel 1: Side-by-side intensity comparison grid ----
        fig, axes = plt.subplots(2, 6, figsize=(22, 8))
        fig.suptitle(
            f"Contour-Weight Ablation — {pid} | {dose} | Sample {sample_i} ({case_type})\n"
            f"Row 1: Display window [-200, 400] HU  |  Row 2: Absolute Error (HU)",
            fontsize=11, fontweight="bold"
        )
        display_lo, display_hi = -200, 400
        err_max = 150.0

        col_data = [("Full-Dose\nReference", f_hu), ("Degraded\nInput", n_hu)] + \
                   [(lam_labels[k], restorations[lambda_order[k]][1]) for k in range(4)]
        col_titles = ["Full-Dose\nReference", "Degraded\nInput"] + lam_labels

        for c, (title, img_hu) in enumerate(col_data):
            ax_top = axes[0, c]
            ax_bot = axes[1, c]
            im_top = ax_top.imshow(img_hu, cmap="gray",
                                   vmin=display_lo, vmax=display_hi, interpolation="nearest")
            ax_top.set_title(title, fontsize=9, fontweight="bold" if c < 2 else "normal")
            ax_top.axis("off")

            if c >= 2:
                lam = lambda_order[c - 2]
                err = np.abs(restorations[lam][1] - f_hu) * body_mask
                im_bot = ax_bot.imshow(err, cmap="hot", vmin=0, vmax=err_max,
                                       interpolation="nearest")
                ax_bot.set_title(f"Error (body)", fontsize=8)
                plt.colorbar(im_bot, ax=ax_bot, fraction=0.046, pad=0.04,
                             label="HU")
            else:
                ax_bot.axis("off")
                if c == 1:
                    deg_err = np.abs(n_hu - f_hu) * body_mask
                    im_bot = ax_bot.imshow(deg_err, cmap="hot", vmin=0, vmax=err_max,
                                           interpolation="nearest")
                    ax_bot.set_title("Degraded Error", fontsize=8)
                    plt.colorbar(im_bot, ax=ax_bot, fraction=0.046, pad=0.04, label="HU")
                else:
                    ax_bot.text(0.5, 0.5, "Reference", ha="center", va="center",
                                transform=ax_bot.transAxes, fontsize=10, color="gray")
            ax_bot.axis("off")

        plt.tight_layout()
        fname = f"comparison_grid_{pid}_{dose}_sample{sample_i:03d}_{case_type}.png"
        fig.savefig(os.path.join(vis_dir, fname), dpi=120, bbox_inches="tight")
        plt.close(fig)

        # ---- Panel 2: Sobel gradient magnitude comparison ----
        fig2, axes2 = plt.subplots(1, 6, figsize=(22, 4))
        fig2.suptitle(
            f"Contour (Sobel Gradient Magnitude) — {pid} | {dose} | Sample {sample_i} ({case_type})",
            fontsize=10, fontweight="bold"
        )
        sobel_data = [("Reference", f_np), ("Degraded", n_np)] + \
                     [(lam_labels[k], restorations[lambda_order[k]][0]) for k in range(4)]
        f_sobel_mag = _get_sobel_magnitude(f_np)
        sobel_vmax = float(np.percentile(f_sobel_mag, 99))
        for c, (title, img_norm) in enumerate(sobel_data):
            mag = _get_sobel_magnitude(img_norm)
            axes2[c].imshow(mag, cmap="inferno", vmin=0, vmax=sobel_vmax, interpolation="nearest")
            axes2[c].set_title(title, fontsize=9,
                               fontweight="bold" if c < 2 else "normal")
            axes2[c].axis("off")
        plt.tight_layout()
        fname2 = f"contour_map_{pid}_{dose}_sample{sample_i:03d}_{case_type}.png"
        fig2.savefig(os.path.join(vis_dir, fname2), dpi=120, bbox_inches="tight")
        plt.close(fig2)

    # ---- Panel 3: Aggregate metric bar charts ----
    df_final = df_all[df_all["snapshot"] == "final"].copy()
    _plot_aggregate_bars(df_final, vis_dir)
    _plot_per_patient_metrics(df_final, vis_dir)
    _plot_dose_metrics(df_final, vis_dir)

    print(f"  Visualizations saved to: {vis_dir}")


def _plot_aggregate_bars(df_final: pd.DataFrame, vis_dir: str):
    """Bar chart comparison of key metrics across 4 lambda values (final checkpoints)."""
    lambdas = [0.00, 0.05, 0.10, 0.20]
    metrics_to_plot = [
        ("psnr_body_db", "Body PSNR (dB)", "higher is better"),
        ("mae_body_hu", "Body MAE (HU)", "lower is better"),
        ("mae_low_density_hu", "Low-Density-Region MAE (HU)", "lower is better"),
        ("contour_mae", "Contour MAE (Sobel gradient)", "lower is better"),
        ("ssim_body", "Body SSIM", "higher is better"),
        ("false_contour_rate", "False-Contour Rate", "lower is better"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()
    for ax_i, (metric, ylabel, direction) in enumerate(metrics_to_plot):
        ax = axes[ax_i]
        means, stds = [], []
        for lam in lambdas:
            sub = df_final[np.isclose(df_final["lambda_contour"], lam)]
            means.append(sub[metric].mean())
            stds.append(sub[metric].std(ddof=1))
        colors = [LAMBDA_COLORS[l] for l in lambdas]
        bars = ax.bar([f"λ={l:.2f}" for l in lambdas], means, yerr=stds,
                      color=colors, alpha=0.85, capsize=5, edgecolor="k", linewidth=0.5)
        ax.set_title(f"{ylabel}\n({direction})", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        # Annotate bars with values
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{m:.3f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Model C Contour-Weight Ablation — Aggregate Metrics (Final 100k Checkpoints)\n"
                 "Error bars: ±1 SD across 100 validation samples", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(vis_dir, "aggregate_metric_bars.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_per_patient_metrics(df_final: pd.DataFrame, vis_dir: str):
    """Per-patient PSNR and MAE across lambda values."""
    lambdas = [0.00, 0.05, 0.10, 0.20]
    patients = sorted(VAL_PATIENTS)
    metrics = [("psnr_body_db", "Body PSNR (dB)"), ("mae_body_hu", "Body MAE (HU)"),
               ("contour_mae", "Contour MAE")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (metric, ylabel) in zip(axes, metrics):
        for lam in lambdas:
            sub = df_final[np.isclose(df_final["lambda_contour"], lam)]
            pat_means = [sub[sub["patient_id"] == p][metric].mean() for p in patients]
            ax.plot(patients, pat_means, marker="o",
                    color=LAMBDA_COLORS[lam], linestyle=LAMBDA_LINESTYLES[lam],
                    linewidth=1.8, markersize=5, label=f"λ={lam:.2f}")
        ax.set_title(f"{ylabel} per Patient\n(Final 100k)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xlabel("Patient", fontsize=8)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(vis_dir, "per_patient_metrics.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_dose_metrics(df_final: pd.DataFrame, vis_dir: str):
    """Per-dose PSNR, MAE, contour MAE across lambda values."""
    lambdas = [0.00, 0.05, 0.10, 0.20]
    doses = ["sim_dose_10pct", "sim_dose_25pct"]
    dose_labels = ["10% dose", "25% dose"]
    metrics = [("psnr_body_db", "Body PSNR (dB)"), ("mae_body_hu", "Body MAE (HU)"),
               ("contour_mae", "Contour MAE")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(doses))
    width = 0.18
    for ax, (metric, ylabel) in zip(axes, metrics):
        for k, lam in enumerate(lambdas):
            sub = df_final[np.isclose(df_final["lambda_contour"], lam)]
            means = [sub[sub["dose_condition"] == d][metric].mean() for d in doses]
            stds  = [sub[sub["dose_condition"] == d][metric].std(ddof=1) for d in doses]
            offset = (k - 1.5) * width
            ax.bar(x + offset, means, yerr=stds, width=width,
                   color=LAMBDA_COLORS[lam], label=f"λ={lam:.2f}",
                   alpha=0.85, capsize=4, edgecolor="k", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(dose_labels, fontsize=8)
        ax.set_title(f"{ylabel}\n(Final 100k)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(vis_dir, "dose_specific_metrics.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Phase 4.6.4 Unified Contour Ablation Evaluation"
    )
    parser.add_argument("--check_only", action="store_true",
                        help="Verify checkpoints and dataset, do not run inference")
    parser.add_argument("--skip_vis",   action="store_true",
                        help="Skip visualization generation")
    parser.add_argument("--skip_bootstrap", action="store_true",
                        help="Skip patient-clustered bootstrap CIs (saves ~2 min)")
    parser.add_argument("--bootstrap_b", type=int, default=BOOTSTRAP_B,
                        help=f"Number of bootstrap resamples (default: {BOOTSTRAP_B})")
    args = parser.parse_args()

    print("=" * 80)
    print("MEDRESTORE GEN — PHASE 4.6.4: UNIFIED CONTOUR ABLATION EVALUATION")
    print("=" * 80)
    print(f"Output directory:       {OUT_DIR}")
    print(f"Visualization directory:{VIS_DIR}")
    print(f"Checkpoints to evaluate: 8 (4 lambda × best + final)")
    print(f"Validation samples:      100 (5 patients × 10 slices × 2 doses)")
    print(f"Test-patient guard:      {sorted(TEST_PATIENTS)} — zero access enforced")
    print()

    # Step 1: Verify all 8 checkpoints
    metadata_rows = verify_all_checkpoints()
    os.makedirs(OUT_DIR, exist_ok=True)
    df_meta = pd.DataFrame(metadata_rows)
    df_meta.to_csv(os.path.join(OUT_DIR, "checkpoint_metadata.csv"), index=False)
    print(f"Checkpoint metadata saved: {OUT_DIR}/checkpoint_metadata.csv")

    # Step 2: Load validation dataset and verify
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"\nDevice: {device} ({dev_name})")

    print("\nLoading validation dataset...")
    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    print(f"  Loaded {len(val_ds)} validation samples.")
    print("  Verifying patient split...")
    verify_dataset_split(val_ds)

    if args.check_only:
        print("\n[--check_only] All preflight checks PASSED. Exiting without inference.")
        return

    # Step 3: Run inference for all 8 checkpoints
    all_records = []
    total_wall_start = time.time()

    for (ckpt_id, lam, snap, label_s, label_l, ckpt_path) in CHECKPOINTS:
        records = evaluate_one_checkpoint(
            ckpt_id, lam, snap, label_s, label_l, ckpt_path,
            val_ds, device
        )
        all_records.extend(records)

    total_wall = time.time() - total_wall_start
    print(f"\nAll 8 checkpoints complete: {len(all_records)} records in {total_wall/60:.1f} min.")

    # Step 4: Assemble per-sample CSV
    df_all = pd.DataFrame(all_records)
    # Verify row count
    assert len(df_all) == 800, f"Expected 800 rows, got {len(df_all)}"
    # Verify no test patients
    test_found = set(df_all["patient_id"]) & TEST_PATIENTS
    assert len(test_found) == 0, f"Test patients found in output: {test_found}"

    per_sample_path = os.path.join(OUT_DIR, "per_sample_metrics.csv")
    df_all.to_csv(per_sample_path, index=False)
    print(f"\nSaved per-sample metrics:    {per_sample_path}  ({len(df_all)} rows)")

    # Step 5: Per-patient, dose-specific, aggregate summaries
    df_per_patient = build_per_patient(df_all)
    df_dose        = build_dose_specific(df_all)
    df_agg         = build_aggregate_comparison(df_all)

    per_patient_path = os.path.join(OUT_DIR, "per_patient_metrics.csv")
    dose_path        = os.path.join(OUT_DIR, "dose_specific_metrics.csv")
    agg_path         = os.path.join(OUT_DIR, "aggregate_comparison.csv")

    df_per_patient.to_csv(per_patient_path, index=False)
    df_dose.to_csv(dose_path, index=False)
    df_agg.to_csv(agg_path, index=False)

    print(f"Saved per-patient metrics:   {per_patient_path}  ({len(df_per_patient)} rows)")
    print(f"Saved dose-specific metrics: {dose_path}  ({len(df_dose)} rows)")
    print(f"Saved aggregate comparison:  {agg_path}  ({len(df_agg)} rows)")

    # Step 6: Patient-clustered bootstrap CIs
    if not args.skip_bootstrap:
        print(f"\nComputing patient-clustered bootstrap CIs (B={args.bootstrap_b})...")
        df_boot = build_bootstrap_table(df_all, n_boot=args.bootstrap_b)
        boot_path = os.path.join(OUT_DIR, "bootstrap_cis.csv")
        df_boot.to_csv(boot_path, index=False)
        print(f"Saved bootstrap CIs:         {boot_path}  ({len(df_boot)} rows)")
    else:
        df_boot = None
        print("  [skip_bootstrap] Skipping bootstrap CI computation.")

    # Step 7: Visualizations
    if not args.skip_vis:
        final_specs = [s for s in CHECKPOINTS if s[2] == "final"]
        generate_comparison_grids(df_all, val_ds, device, VIS_DIR, final_specs)
    else:
        print("\n  [skip_vis] Skipping visualization generation.")

    # Step 8: Console summary table
    print("\n" + "=" * 100)
    print("AGGREGATE RESULTS SUMMARY (Final 100k Checkpoints — Primary Equal-Budget Comparison)")
    print("=" * 100)
    df_final_agg = df_agg[df_agg["snapshot"] == "final"].copy()
    for _, row in df_final_agg.iterrows():
        print(
            f"  {row['label']:18s} | "
            f"PSNR body: {row['psnr_body_db_mean']:5.2f}±{row['psnr_body_db_std']:.2f}dB | "
            f"MAE body: {row['mae_body_hu_mean']:6.1f}±{row['mae_body_hu_std']:.1f}HU | "
            f"Low-Density MAE: {row['mae_low_density_hu_mean']:5.1f}±{row['mae_low_density_hu_std']:.1f}HU | "
            f"Contour MAE: {row['contour_mae_mean']:.4f}±{row['contour_mae_std']:.4f} | "
            f"SSIM body: {row['ssim_body_mean']:.4f}±{row['ssim_body_std']:.4f}"
        )
    print()
    print("SECONDARY RESULTS (Best-Validation Checkpoints)")
    print("-" * 100)
    df_best_agg = df_agg[df_agg["snapshot"] == "best"].copy()
    for _, row in df_best_agg.iterrows():
        print(
            f"  {row['label']:18s} | "
            f"PSNR body: {row['psnr_body_db_mean']:5.2f}±{row['psnr_body_db_std']:.2f}dB | "
            f"MAE body: {row['mae_body_hu_mean']:6.1f}±{row['mae_body_hu_std']:.1f}HU | "
            f"Low-Density MAE: {row['mae_low_density_hu_mean']:5.1f}±{row['mae_low_density_hu_std']:.1f}HU | "
            f"Contour MAE: {row['contour_mae_mean']:.4f}±{row['contour_mae_std']:.4f} | "
            f"SSIM body: {row['ssim_body_mean']:.4f}±{row['ssim_body_std']:.4f}"
        )
    print()

    # Step 9: Verify protected baselines are intact
    print("\nVerifying protected baseline hashes (65/65)...")
    hash_check_script = "reports/phase_3b_1_3/_hash_check.py"
    if os.path.exists(hash_check_script):
        import subprocess
        result = subprocess.run(
            [sys.executable, hash_check_script],
            capture_output=True, text=True
        )
        if "65/65" in result.stdout and "PASS" in result.stdout:
            print("  Protected baselines: 65/65 PASS ✓")
        else:
            print("  [WARN] Protected baseline check output:")
            print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    else:
        print(f"  [SKIP] Hash check script not found at {hash_check_script}")

    print("\n" + "=" * 80)
    print("PHASE 4.6.4 EVALUATION COMPLETE")
    print(f"  Per-sample CSV:    {per_sample_path}")
    print(f"  Per-patient CSV:   {per_patient_path}")
    print(f"  Dose-specific CSV: {dose_path}")
    print(f"  Aggregate CSV:     {agg_path}")
    print(f"  Checkpoint meta:   {OUT_DIR}/checkpoint_metadata.csv")
    if not args.skip_bootstrap:
        print(f"  Bootstrap CIs:     {OUT_DIR}/bootstrap_cis.csv")
    print(f"  Visualizations:    {VIS_DIR}/")
    print("=" * 80)


if __name__ == "__main__":
    main()
