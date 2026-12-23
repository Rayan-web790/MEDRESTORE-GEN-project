"""
MedRestore Gen — Phase 4.5.1: Unified Validation Comparison Builder
Script: scripts/phase4/analysis/build_unified_benchmark_comparison.py

Assembles the unified benchmark comparison CSV covering:
  - Degraded Input (baseline, computed from same 100 validation samples)
  - Baseline P1 (NLM)
  - Baseline P2 Final (100k) [Primary Equal-Budget]
  - Model A (100k)
  - Model B (100k)
  - Model C Final (100k)
  - Baseline P2 Best (75k) [Secondary Best-Validation Checkpoint]
  - Model C Best (90k) [Secondary Best-Validation Checkpoint]

Reads existing per-slice CSVs from previous evaluations.
Outputs:
  1. logs/phase4/unified_benchmark_comparison.csv  (all models, all 100 samples merged)
  2. logs/phase4/unified_benchmark_summary.csv     (mean ± std per model, all metrics)
  3. logs/phase4/unified_patient_level_summary.csv (per-patient x per-model summary)
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))

OUT_DIR = "logs/phase4"
os.makedirs(OUT_DIR, exist_ok=True)

# Source CSVs - per-slice results for each model
SOURCES = {
    "Baseline P1 (NLM)":          "logs/phase4/baseline_p1/full_validation_metrics_nlm.csv",
    "Baseline P2 Final (100k)":   "logs/phase4/baseline_p2/full_validation_metrics_final_100k.csv",
    "Model A (100k)":              "logs/phase4/model_a/full_validation_metrics_rerun.csv",
    "Model B (100k)":              "logs/phase4/model_b/full_validation_metrics.csv",
    "Model C Final (100k)":        "logs/phase4/model_c/full_validation_metrics_final_100k.csv",
    "Baseline P2 Best (75k)":     "logs/phase4/baseline_p2/full_validation_metrics_best_75k.csv",
    "Model C Best (90k)":          "logs/phase4/model_c/full_validation_metrics_best_90k.csv",
}

METRICS = [
    ("psnr_body_db",        "Body PSNR (dB)"),
    ("ssim_body",           "Body SSIM"),
    ("mae_body_hu",         "Body MAE (HU)"),
    ("rmse_body_hu",        "Body RMSE (HU)"),
    ("mae_low_density_hu",  "Low-Density-Region MAE (HU)"),
    ("rmse_low_density_hu", "Low-Density-Region RMSE (HU)"),
    ("contour_mae",         "Contour MAE"),
    ("psnr_global_db",      "Global PSNR (dB)"),
    ("ssim_global",         "Global SSIM"),
    ("inference_time_sec",  "Inference Time (s/slice)"),
]

# Hardware device and method mapping for timing transparency
DEVICE_MAP = {
    "Degraded Input":             "N/A",
    "Baseline P1 (NLM)":          "CPU (single-thread, fast_mode)",
    "Baseline P2 Final (100k)":   "GPU (cuda:0, single-pass forward)",
    "Model A (100k)":              "GPU (cuda:0, DDIM 50 steps)",
    "Model B (100k)":              "GPU (cuda:0, DDIM 50 steps)",
    "Model C Final (100k)":        "GPU (cuda:0, DDIM 50 steps)",
    "Baseline P2 Best (75k)":     "GPU (cuda:0, single-pass forward)",
    "Model C Best (90k)":          "GPU (cuda:0, DDIM 50 steps)",
}


def build_degraded_input_rows(df_ref):
    """Build degraded-input rows from the mae_body_hu_degraded column of any per-slice CSV."""
    rows = []
    for _, r in df_ref.iterrows():
        rows.append({
            "model": "Degraded Input",
            "patient_id": r["patient_id"],
            "dose_condition": r["dose_condition"],
            "slice_idx": r["slice_idx"],
            "mae_body_hu": r["mae_body_hu_degraded"],
            "mae_low_density_hu": r.get("mae_low_density_hu_degraded", np.nan),
            "rmse_low_density_hu": np.nan,
            "psnr_body_db": np.nan,
            "ssim_body": np.nan,
            "rmse_body_hu": np.nan,
            "contour_mae": np.nan,
            "psnr_global_db": np.nan,
            "ssim_global": np.nan,
            "inference_time_sec": np.nan,
        })
    return pd.DataFrame(rows)


def load_and_harmonize(label, csv_path):
    """Load a per-slice CSV, add model label, return selected columns."""
    if not os.path.exists(csv_path):
        print(f"  [SKIP] {label}: file not found ({csv_path})")
        return None
    df = pd.read_csv(csv_path)
    df["model"] = label
    cols_to_keep = ["model", "patient_id", "dose_condition", "slice_idx"]
    for col, _ in METRICS:
        if col in df.columns:
            cols_to_keep.append(col)
        else:
            df[col] = np.nan
            cols_to_keep.append(col)
    return df[cols_to_keep]


def main():
    print("=" * 75)
    print("BUILDING UNIFIED BENCHMARK COMPARISON (PHASE 4.5.1)")
    print("=" * 75)

    all_dfs = []
    df_ref = None

    for label, path in SOURCES.items():
        df = load_and_harmonize(label, path)
        if df is not None:
            all_dfs.append(df)
            if df_ref is None:
                df_ref = pd.read_csv(path)
            print(f"  Loaded {len(df)} rows for: {label}")

    if df_ref is None:
        print("[ERROR] No source CSVs found. Exiting.")
        return

    # Build degraded input rows
    df_deg = build_degraded_input_rows(df_ref)
    all_dfs.insert(0, df_deg)
    print(f"  Built {len(df_deg)} rows for: Degraded Input")

    # Concatenate all
    df_all = pd.concat(all_dfs, ignore_index=True)
    out_comparison = os.path.join(OUT_DIR, "unified_benchmark_comparison.csv")
    df_all.to_csv(out_comparison, index=False)
    print(f"\nSaved unified per-slice CSV: {out_comparison} ({len(df_all)} rows)")

    # Model presentation order
    PRIMARY_MODELS = [
        "Degraded Input",
        "Baseline P1 (NLM)",
        "Baseline P2 Final (100k)",
        "Model A (100k)",
        "Model B (100k)",
        "Model C Final (100k)",
    ]

    SECONDARY_MODELS = [
        "Baseline P2 Best (75k)",
        "Model C Best (90k)",
    ]

    ALL_MODELS = PRIMARY_MODELS + SECONDARY_MODELS

    # Degraded baseline mean Body MAE for delta computation
    deg_body_mae_mean = df_all[df_all["model"] == "Degraded Input"]["mae_body_hu"].mean()

    # Build model-level summary
    summary_rows = []
    for model_label in ALL_MODELS:
        g = df_all[df_all["model"] == model_label]
        if len(g) == 0:
            continue
        row = {
            "model": model_label,
            "category": "Primary (Equal-Budget 100k)" if model_label in PRIMARY_MODELS else "Secondary (Best-Validation Snapshot)",
            "device": DEVICE_MAP.get(model_label, "N/A"),
            "n_samples": len(g)
        }
        for col, name in METRICS:
            vals = g[col].dropna()
            row[f"{col}_mean"] = vals.mean() if len(vals) > 0 else np.nan
            row[f"{col}_std"] = vals.std() if len(vals) > 0 else np.nan

        # Delta from degraded input
        if "mae_body_hu_mean" in row and not np.isnan(row["mae_body_hu_mean"]):
            row["delta_mae_body_from_degraded"] = row["mae_body_hu_mean"] - deg_body_mae_mean
        else:
            row["delta_mae_body_from_degraded"] = np.nan

        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    out_summary = os.path.join(OUT_DIR, "unified_benchmark_summary.csv")
    df_summary.to_csv(out_summary, index=False)
    print(f"Saved benchmark summary: {out_summary}")

    print(f"\n{'='*110}")
    print(f"PRIMARY EQUAL-BUDGET BENCHMARK COMPARISON (100k Microbatches / 12,500 Steps)")
    print(f"{'='*110}")
    print(f"{'Model':<26} | {'Body PSNR (dB)':<16} | {'Body SSIM':<14} | {'Body MAE (HU)':<16} | {'LowD MAE (HU)':<16} | {'Contour MAE':<14} | {'Inference':<10}")
    print("-" * 110)
    for r in summary_rows:
        if r["model"] in PRIMARY_MODELS:
            psnr_s = f"{r.get('psnr_body_db_mean', np.nan):.2f} ± {r.get('psnr_body_db_std', np.nan):.2f}" if not np.isnan(r.get('psnr_body_db_mean', np.nan)) else "N/A"
            ssim_s = f"{r.get('ssim_body_mean', np.nan):.4f} ± {r.get('ssim_body_std', np.nan):.4f}" if not np.isnan(r.get('ssim_body_mean', np.nan)) else "N/A"
            mae_s  = f"{r.get('mae_body_hu_mean', np.nan):.1f} ± {r.get('mae_body_hu_std', np.nan):.1f}"
            low_s  = f"{r.get('mae_low_density_hu_mean', np.nan):.1f} ± {r.get('mae_low_density_hu_std', np.nan):.1f}"
            cnt_s  = f"{r.get('contour_mae_mean', np.nan):.4f} ± {r.get('contour_mae_std', np.nan):.4f}" if not np.isnan(r.get('contour_mae_mean', np.nan)) else "N/A"
            time_val = r.get('inference_time_sec_mean', np.nan)
            time_s = f"{time_val*1000:.1f} ms" if time_val < 1.0 else f"{time_val:.2f} s" if not np.isnan(time_val) else "N/A"
            print(f"{r['model']:<26} | {psnr_s:<16} | {ssim_s:<14} | {mae_s:<16} | {low_s:<16} | {cnt_s:<14} | {time_s:<10}")

    print(f"\n{'='*110}")
    print(f"SECONDARY BEST-VALIDATION BENCHMARKS")
    print(f"{'='*110}")
    print(f"{'Model':<26} | {'Body PSNR (dB)':<16} | {'Body SSIM':<14} | {'Body MAE (HU)':<16} | {'LowD MAE (HU)':<16} | {'Contour MAE':<14} | {'Inference':<10}")
    print("-" * 110)
    for r in summary_rows:
        if r["model"] in SECONDARY_MODELS:
            psnr_s = f"{r.get('psnr_body_db_mean', np.nan):.2f} ± {r.get('psnr_body_db_std', np.nan):.2f}"
            ssim_s = f"{r.get('ssim_body_mean', np.nan):.4f} ± {r.get('ssim_body_std', np.nan):.4f}"
            mae_s  = f"{r.get('mae_body_hu_mean', np.nan):.1f} ± {r.get('mae_body_hu_std', np.nan):.1f}"
            low_s  = f"{r.get('mae_low_density_hu_mean', np.nan):.1f} ± {r.get('mae_low_density_hu_std', np.nan):.1f}"
            cnt_s  = f"{r.get('contour_mae_mean', np.nan):.4f} ± {r.get('contour_mae_std', np.nan):.4f}"
            time_val = r.get('inference_time_sec_mean', np.nan)
            time_s = f"{time_val*1000:.1f} ms" if time_val < 1.0 else f"{time_val:.2f} s"
            print(f"{r['model']:<26} | {psnr_s:<16} | {ssim_s:<14} | {mae_s:<16} | {low_s:<16} | {cnt_s:<14} | {time_s:<10}")

    # Build patient-level summary
    patient_rows = []
    for model_label in ALL_MODELS:
        g_model = df_all[df_all["model"] == model_label]
        if len(g_model) == 0:
            continue
        for pid in sorted(g_model["patient_id"].unique()):
            g = g_model[g_model["patient_id"] == pid]
            row = {"model": model_label, "patient_id": pid, "n_samples": len(g)}
            for col, name in METRICS:
                vals = g[col].dropna()
                row[f"{col}_mean"] = vals.mean() if len(vals) > 0 else np.nan
                row[f"{col}_std"] = vals.std() if len(vals) > 0 else np.nan
            patient_rows.append(row)

    df_patient = pd.DataFrame(patient_rows)
    out_patient = os.path.join(OUT_DIR, "unified_patient_level_summary.csv")
    df_patient.to_csv(out_patient, index=False)
    print(f"\nSaved patient-level summary: {out_patient}")

    print("\n--- Patient-Level Body MAE (HU) by Model ---")
    pivot = df_patient.pivot_table(values="mae_body_hu_mean", index="patient_id", columns="model", aggfunc="mean")
    for col in [c for c in ALL_MODELS if c in pivot.columns]:
        print(f"\n  {col}:")
        for pid in sorted(pivot.index):
            val = pivot.loc[pid, col]
            print(f"    {pid}: {val:.1f} HU")

    print("\nUnified Benchmark Comparison Update Complete!")


if __name__ == "__main__":
    main()
