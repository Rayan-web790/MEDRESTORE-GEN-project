"""Phase 4.11.6 analysis of the full validation verification outputs.

Reads only files under the Phase 4.11.6 output root and the Phase 4.11.4 smoke
directory. Validation split only; no test identifiers are read.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.evaluation.sign_flip import exact_paired_sign_flip  # noqa: E402

OUT = "logs/phase4/phase4_11_6_full_validation"
SMOKE = "logs/phase4/phase4_11_4_validation_smoke"
ARMS = ["A", "C_lambda_0.05", "C_lambda_0.10", "P2", "NLM"]
METRICS = [
    "psnr_body_mse_db", "mae_body_hu", "contour_mae_sobel",
    "psnr_global_db", "ssim_global", "ssim_bgfilled", "ssim_body_windowed",
    "mae_outside_body_hu", "rmse_outside_body_hu",
]
FCR_KEYS = ["fcr_t%03d_d%d" % (int(t * 100), d)
            for t in (0.10, 0.15, 0.20) for d in (1, 2, 3)]
CONTRASTS = [
    ("A", "P2"), ("C_lambda_0.05", "P2"), ("C_lambda_0.10", "P2"),
    ("C_lambda_0.05", "A"), ("C_lambda_0.10", "C_lambda_0.05"),
]
CO_PRIMARY = [("psnr_body_mse_db", True), ("mae_body_hu", False),
              ("contour_mae_sobel", False)]


def read_csv(path):
    with open(os.path.join(ROOT, path), "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(row, key):
    value = row.get(key)
    if value is None or value == "" or value == "None":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def mean(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def sd(values, ddof=1):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.std(vals, ddof=ddof)) if len(vals) > 1 else None


def load_restoration():
    rows = []
    per_arm = {}
    for arm in ARMS:
        path = os.path.join(OUT, "restoration", "by_arm", arm,
                            "restoration_per_sample.csv")
        arm_rows = read_csv(path)
        for row in arm_rows:
            row["arm"] = arm
        rows.extend(arm_rows)
        per_arm[arm] = arm_rows
    return rows, per_arm


def main() -> int:
    rows, per_arm = load_restoration()
    patients = sorted({r["patient_id"] for r in rows})
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "patients": patients,
        "n_samples_per_arm": len(per_arm[ARMS[0]]),
        "arms": {},
    }

    # ---- Per-arm metric means and patient-level means --------------------
    by_arm_patient = defaultdict(list)
    for row in rows:
        by_arm_patient[(row["arm"], row["patient_id"])].append(row)

    for arm in ARMS:
        arm_rows = per_arm[arm]
        entry = {
            "attempted": len(arm_rows),
            "valid": len(arm_rows),
            "failed": 0,
            "metrics": {m: mean([f(r, m) for r in arm_rows]) for m in METRICS},
            "metric_sd": {m: sd([f(r, m) for r in arm_rows]) for m in METRICS},
            "psnr_body_status": {
                "perfect": sum(1 for r in arm_rows
                               if r.get("psnr_body_status") == "perfect"),
                "empty_mask": sum(1 for r in arm_rows
                                  if r.get("psnr_body_status") == "empty_mask"),
                "ok": sum(1 for r in arm_rows
                          if r.get("psnr_body_status") not in ("perfect", "empty_mask")),
            },
            "outside_body_status": {
                "empty_mask": sum(1 for r in arm_rows
                                  if r.get("outside_body_status") == "empty_mask"),
            },
            "fcr_grid": {k: mean([f(r, k) for r in arm_rows]) for k in FCR_KEYS},
            "fcr_primary_mean": mean([f(r, "fcr_t015_d2") for r in arm_rows]),
            "patient_level": {},
        }
        for pid in patients:
            prows = by_arm_patient[(arm, pid)]
            entry["patient_level"][pid] = {"n_samples": len(prows)}
            entry["patient_level"][pid].update(
                {m: mean([f(r, m) for r in prows]) for m in METRICS})
            entry["patient_level"][pid]["fcr_t015_d2"] = mean(
                [f(r, "fcr_t015_d2") for r in prows])
        entry["patient_balanced"] = {
            m: mean([entry["patient_level"][p][m] for p in patients])
            for m in METRICS
        }
        entry["patient_balanced"]["fcr_t015_d2"] = mean(
            [entry["patient_level"][p]["fcr_t015_d2"] for p in patients])
        result["arms"][arm] = entry

    # ---- Smoke comparison on the 10 shared samples -----------------------
    smoke_rows = read_csv(os.path.join(SMOKE, "restoration_per_sample.csv"))
    index = {(r["sample_id"], r["arm"]): r for r in rows}
    diffs = defaultdict(list)
    missing = []
    compared = 0
    for srow in smoke_rows:
        key = (srow["sample_id"], srow["arm"])
        nrow = index.get(key)
        if nrow is None:
            missing.append(key)
            continue
        compared += 1
        for m in METRICS + FCR_KEYS:
            a, b = f(srow, m), f(nrow, m)
            if a is not None and b is not None:
                diffs[m].append(abs(a - b))
    result["smoke_comparison"] = {
        "smoke_rows": len(smoke_rows),
        "compared_rows": compared,
        "missing_rows": missing,
        "max_abs_diff": {m: (max(v) if v else None) for m, v in diffs.items()},
        "n_diff_gt_1e-6": {m: sum(1 for x in v if x > 1e-6) for m, v in diffs.items()},
    }

    # ---- Downstream -------------------------------------------------------
    dsum = json.load(open(os.path.join(ROOT, OUT, "segmentation_downstream",
                                       "segmentation_summary.json"), encoding="utf-8"))
    dcond = read_csv(os.path.join(OUT, "segmentation_downstream",
                                  "segmentation_by_condition_seed.csv"))
    dpatient = read_csv(os.path.join(OUT, "segmentation_downstream",
                                     "segmentation_per_patient.csv"))
    result["downstream"] = {
        "attempted": dsum["attempted"],
        "valid": dsum["valid"],
        "failed": dsum["failed"],
        "n_checkpoints": len(dsum["checkpoints"]),
        "by_condition_seed": [
            {
                "condition": r["condition"], "seed": int(r["seed"]),
                "patient_balanced_mean": f(r, "patient_balanced_mean") or f(r, "macro_dice"),
                "patient_balanced_mean_value": f(r, "patient_balanced_mean"),
                "patient_sd": f(r, "patient_sd"),
                "n_patients_used": int(float(r["n_patients_used"])),
                "n_patients_missing": int(float(r["n_patients_missing"])),
                "patient_values": r.get("patient_values"),
                "pooled_macro_dice": f(r, "pooled_macro_dice"),
                "pooled_pixel_accuracy": f(r, "pooled_pixel_accuracy"),
            }
            for r in dcond
        ],
        "patient_rows": len(dpatient),
    }
    by_cond = defaultdict(list)
    for row in dcond:
        by_cond[row["condition"]].append(f(row, "patient_balanced_mean"))
    result["downstream"]["by_condition"] = {
        c: {"mean": mean(v), "sd": sd(v), "n_seeds": len(v)}
        for c, v in sorted(by_cond.items())
    }

    # ---- Utility ----------------------------------------------------------
    usum = json.load(open(os.path.join(ROOT, OUT, "segmentation_utility",
                                       "segmentation_summary.json"), encoding="utf-8"))
    uarm = read_csv(os.path.join(OUT, "segmentation_utility",
                                 "segmentation_by_arm.csv"))
    result["utility"] = {
        "attempted": usum["attempted"],
        "valid": usum["valid"],
        "failed": usum["failed"],
        "segmenter": usum["segmenter"],
        "retrain_segmenter": usum["retrain_segmenter"],
        "fine_tune_segmenter": usum["fine_tune_segmenter"],
        "by_arm": [
            {
                "arm": r["arm"],
                "patient_balanced_mean": f(r, "patient_balanced_mean"),
                "patient_sd": f(r, "patient_sd"),
                "patient_values": r.get("patient_values"),
                "n_patients_used": int(float(r["n_patients_used"])),
                "pooled_macro_dice": f(r, "pooled_macro_dice"),
                "pooled_pixel_accuracy": f(r, "pooled_pixel_accuracy"),
            }
            for r in uarm
        ],
    }

    # ---- Timing and uncertainty ------------------------------------------
    timing = json.load(open(os.path.join(ROOT, OUT, "timing",
                                         "timing_validation.json"), encoding="utf-8"))
    smoke_timing = json.load(open(os.path.join(ROOT, SMOKE,
                                               "timing_validation_smoke.json"),
                                  encoding="utf-8"))
    smoke_median = {r["arm"]: r["median_sec"] for r in smoke_timing["results"]}
    timing_rows = []
    for r in timing["results"]:
        base = smoke_median.get(r["arm"])
        timing_rows.append({
            "arm": r["arm"], "scope": r["scope"], "median_sec": r["median_sec"],
            "iqr_sec": r["iqr_sec"], "mean_sec": r["mean_sec"], "sd_sec": r["sd_sec"],
            "smoke_median_sec": base,
            "ratio_vs_smoke": (r["median_sec"] / base) if base else None,
        })
    result["timing"] = {"sample_id": timing["sample_id"], "rows": timing_rows}

    unc = json.load(open(os.path.join(ROOT, OUT, "uncertainty",
                                      "uncertainty_k5_validation.json"),
                         encoding="utf-8"))
    smoke_unc = json.load(open(os.path.join(ROOT, SMOKE,
                                            "uncertainty_k5_validation_smoke.json"),
                               encoding="utf-8"))
    result["uncertainty"] = {
        "sample_id": unc["sample_id"], "sample_key": unc["sample_key"],
        "k": unc["k"], "std_mean": unc["std_mean"],
        "smoke_sample_id": smoke_unc["sample_id"],
        "smoke_std_mean": smoke_unc["std_mean"],
        "abs_diff_vs_smoke": abs(unc["std_mean"] - smoke_unc["std_mean"]),
        "terminology": unc["terminology"],
        "calibrated_predictive_uncertainty": unc["calibrated_predictive_uncertainty"],
        "mean_shape": unc["mean_shape"], "std_shape": unc["std_shape"],
    }

    # ---- Patient-level contrasts (exploratory only) ----------------------
    contrasts = []
    for cand, comp in CONTRASTS:
        for metric, higher_better in CO_PRIMARY:
            diffs_p = [
                result["arms"][cand]["patient_level"][p][metric]
                - result["arms"][comp]["patient_level"][p][metric]
                for p in patients
            ]
            res = exact_paired_sign_flip(diffs_p)
            contrasts.append({
                "candidate": cand, "comparator": comp, "metric": metric,
                "higher_is_better": higher_better,
                "patient_effects": diffs_p,
                "mean_effect": float(np.mean(diffs_p)),
                "sd_effect": float(np.std(diffs_p, ddof=1)),
                "p_value": res.p_value,
                "min_attainable_p": res.min_attainable_p,
                "n_positive": res.n_positive, "n_negative": res.n_negative,
                "interpretation": "exploratory only; N=5 floor 0.0625",
            })
    result["contrasts"] = contrasts
    result["contrast_floor"] = min(c["min_attainable_p"] for c in contrasts)
    result["n_hypotheses"] = len(contrasts)

    # ---- Write outputs ----------------------------------------------------
    write_json(os.path.join(OUT, "analysis", "analysis_summary.json"), result)
    write_csv(os.path.join(OUT, "analysis", "restoration_by_arm.csv"), [
        {"arm": arm, **result["arms"][arm]["metrics"],
         **result["arms"][arm]["fcr_grid"],
         "fcr_t015_d2_primary": result["arms"][arm]["fcr_primary_mean"]}
        for arm in ARMS
    ])
    write_csv(os.path.join(OUT, "analysis", "restoration_patient_level.csv"), [
        {"arm": arm, "patient_id": pid, **result["arms"][arm]["patient_level"][pid]}
        for arm in ARMS for pid in patients
    ])
    write_csv(os.path.join(OUT, "analysis", "contrasts_exploratory.csv"), [
        {"candidate": c["candidate"], "comparator": c["comparator"],
         "metric": c["metric"], "mean_effect": c["mean_effect"],
         "sd_effect": c["sd_effect"], "p_value": c["p_value"],
         "min_attainable_p": c["min_attainable_p"],
         "n_positive": c["n_positive"], "n_negative": c["n_negative"],
         "patient_effects": c["patient_effects"],
         "interpretation": c["interpretation"]}
        for c in contrasts
    ])
    write_csv(os.path.join(OUT, "analysis", "timing_comparison.csv"), timing_rows)

    print(json.dumps({
        "arms": {a: result["arms"][a]["metrics"] for a in ARMS},
        "downstream_by_condition": result["downstream"]["by_condition"],
        "utility": result["utility"]["by_arm"],
        "smoke_max_abs_diff": result["smoke_comparison"]["max_abs_diff"],
        "smoke_rows_compared": result["smoke_comparison"]["compared_rows"],
        "uncertainty": result["uncertainty"],
        "contrast_floor": result["contrast_floor"],
    }, indent=2, default=str))
    return 0


def write_json(path, payload):
    full = os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")


def write_csv(path, rows):
    if not rows:
        return
    full = os.path.join(ROOT, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
