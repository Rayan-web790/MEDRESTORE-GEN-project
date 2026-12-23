"""Workstream 1: evaluate Fold 1 checkpoints on the 50-slice validation set.

Uses the Stage 3F 50-slice manifest and shared full-image evaluator.
Evaluates every available P2, P2+Sobel and RED-CNN checkpoint on the
complete 50-slice Fold 1 validation set, plus NLM. Selects each neural
checkpoint by lowest validation L1 (normalized, body mask). No test data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet
from scripts.phase4.models.redcnn import REDCNN
from scripts.phase4.stage3f.stage3f_shared_evaluator import (
    norm_to_hu, body_mask, compute_l1, compute_psnr, compute_ssim_bgfilled,
    compute_ssim,
)
from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics

MANIFEST = "reports/research_continuation/stage3f/stage3f_50slice_manifest.csv"
OUT_DIR = "experiments/results_sprint_2026/fold1_50slice_validation"
REPORT_DIR = "reports/results_sprint_2026"

FOLD_ID = 1
VAL_PATIENTS = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]
DOSE_FRACTION = 0.25  # real TCIA low-dose treated as ~quarter dose for conditioning
HU_MIN, HU_MAX = -1000.0, 1500.0


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(8192), b""):
            h.update(c)
    return h.hexdigest()


def load_dicom_norm(rel_path):
    import pydicom
    path = os.path.join(ROOT, rel_path.replace("\\", "/"))
    ds = pydicom.dcmread(path)
    stored = np.asarray(ds.pixel_array)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", -1024.0))
    hu = stored.astype(np.float32) * np.float32(slope) + np.float32(intercept)
    hu = np.clip(hu, HU_MIN, HU_MAX)
    norm = (2.0 * ((hu - HU_MIN) / (HU_MAX - HU_MIN)) - 1.0).astype(np.float32)
    return norm, hu


def load_rows():
    df = pd.read_csv(MANIFEST)
    df = df[df["patient_id"].isin(VAL_PATIENTS)].copy()
    return df


def make_rows_list(df):
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "patient_id": str(r["patient_id"]),
            "slice_id": int(r["slice_id"]),
            "full_path": str(r["reference_image_path"]),
            "low_path": str(r["input_image_path"]),
            "spacing": str(r["pixel_spacing"]),
            "rows": int(r["rows"]),
            "cols": int(r["cols"]),
        })
    return rows


def eval_nlm(noisy_norm):
    from scripts.phase4.models.variants import BaselineP1_NonLocalMeans
    nlm = BaselineP1_NonLocalMeans(patch_size=7, patch_distance=11, h_factor=2.0)
    out = nlm.denoise_slice(noisy_norm)
    return np.asarray(out, dtype=np.float32)


def run_p2(ckpt_path, noisy_norm):
    device = torch.device("cuda:0")
    model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model = model.to(device).eval()
    x = torch.from_numpy(noisy_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    d = torch.tensor(DOSE_FRACTION, dtype=torch.float32).to(device)
    with torch.no_grad():
        out = model.restore(x, d)
    return out.squeeze().cpu().numpy().astype(np.float32)


def run_redcnn(ckpt_path, noisy_norm):
    device = torch.device("cuda:0")
    model = REDCNN(in_channels=1, out_channels=1, base_filters=64)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model = model.to(device).eval()
    x = torch.from_numpy(noisy_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    with torch.no_grad():
        out = model(x)
    return out.squeeze().cpu().numpy().astype(np.float32)


def compute_metrics(pred_norm, ref_norm):
    pred_hu = norm_to_hu(pred_norm)
    ref_hu = norm_to_hu(ref_norm)
    bm = body_mask(ref_hu)
    l1_norm = compute_l1(pred_norm, ref_norm, bm)
    l1_hu = compute_l1(pred_hu, ref_hu, bm)
    psnr = compute_psnr(pred_norm, ref_norm, bm)
    ssim_bg = compute_ssim_bgfilled(pred_norm, ref_norm, bm)
    ssim = compute_ssim(pred_norm, ref_norm, mask=bm)
    cm = corrected_restoration_metrics(pred_norm, ref_norm, body_mask=bm)
    return {
        "l1_norm_body": l1_norm,
        "mae_body_hu": l1_hu,
        "psnr_body_db": psnr,
        "ssim_bgfilled": ssim_bg,
        "ssim_body_windowed": cm.get("ssim_body_windowed"),
        "contour_mae_sobel": cm.get("contour_mae_sobel"),
        "mae_outside_body_hu": cm.get("mae_outside_body_hu"),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    df = load_rows()
    rows = make_rows_list(df)
    print(f"Loaded {len(rows)} validation slices across {len(set(r['patient_id'] for r in rows))} patients")

    # preload arrays
    data = []
    for r in rows:
        ref_norm, ref_hu = load_dicom_norm(r["full_path"])
        noisy_norm, noisy_hu = load_dicom_norm(r["low_path"])
        data.append((r, ref_norm, noisy_norm))

    # checkpoint lists
    p2_ckpts = {
        "step_3125": "experiments/cv_2026/fold_1/p2/checkpoint_step_3125.pt",
        "step_6250": "experiments/cv_2026/fold_1/p2/checkpoint_step_6250.pt",
        "step_9375": "experiments/cv_2026/fold_1/p2/checkpoint_step_9375.pt",
        "step_12500": "experiments/cv_2026/fold_1/p2/checkpoint_step_12500.pt",
        "best": "experiments/cv_2026/fold_1/p2/best_checkpoint.pt",
        "latest": "experiments/cv_2026/fold_1/p2/latest_checkpoint.pt",
    }
    sobel_ckpts = {
        "step_3125": "experiments/cv_2026/fold_1/p2_sobel/checkpoint_step_3125.pt",
        "step_6250": "experiments/cv_2026/fold_1/p2_sobel/checkpoint_step_6250.pt",
        "step_9375": "experiments/cv_2026/fold_1/p2_sobel/checkpoint_step_9375.pt",
        "step_12500": "experiments/cv_2026/fold_1/p2_sobel/checkpoint_step_12500.pt",
        "best": "experiments/cv_2026/fold_1/p2_sobel/best_checkpoint.pt",
        "latest": "experiments/cv_2026/fold_1/p2_sobel/latest_checkpoint.pt",
    }
    red_ckpts = {
        "step_3125": "experiments/cv_2026/fold_1/redcnn/checkpoints/checkpoint_step_3125.pt",
        "step_6250": "experiments/cv_2026/fold_1/redcnn/checkpoints/checkpoint_step_6250.pt",
        "step_9375": "experiments/cv_2026/fold_1/redcnn/checkpoints/checkpoint_step_9375.pt",
        "step_12500": "experiments/cv_2026/fold_1/redcnn/checkpoints/checkpoint_step_12500.pt",
        "best": "experiments/cv_2026/fold_1/redcnn/checkpoints/best_checkpoint.pt",
        "latest": "experiments/cv_2026/fold_1/redcnn/checkpoints/latest_checkpoint.pt",
    }

    arms = []
    # NLM (no checkpoint)
    arms.append(("NLM", "nlm", None, None))
    for name, path in p2_ckpts.items():
        arms.append(("P2", f"p2_{name}", path, "p2"))
    for name, path in sobel_ckpts.items():
        arms.append(("P2+Sobel", f"sobel_{name}", path, "sobel"))
    for name, path in red_ckpts.items():
        arms.append(("RED-CNN", f"redcnn_{name}", path, "redcnn"))

    # per-slice records
    per_slice = []
    # track val L1 per (arm_family, ckpt_label) for selection
    selection = {"P2": {}, "P2+Sobel": {}, "RED-CNN": {}}

    t0 = time.time()
    for ai, (family, label, ckpt, kind) in enumerate(arms):
        print(f"\n=== Arm {ai+1}/{len(arms)}: {family} {label} ===", flush=True)
        t_arm = time.time()
        for (r, ref_norm, noisy_norm) in data:
            if family == "NLM":
                pred = eval_nlm(noisy_norm)
            elif kind == "p2":
                pred = run_p2(ckpt, noisy_norm)
            elif kind == "sobel":
                pred = run_p2(ckpt, noisy_norm)
            else:
                pred = run_redcnn(ckpt, noisy_norm)
            m = compute_metrics(pred, ref_norm)
            row_out = {
                "patient_id": r["patient_id"],
                "slice_id": r["slice_id"],
                "arm_family": family,
                "checkpoint_label": label,
                "checkpoint_path": ckpt if ckpt else "N/A",
                **m,
            }
            per_slice.append(row_out)
            # accumulate selection L1
            if family in selection:
                selection[family].setdefault(label, []).append(m["l1_norm_body"])
        print(f"  done {len(data)} slices in {time.time()-t_arm:.1f}s", flush=True)

    # write per-slice
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, "fold1_val_per_slice.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_slice[0].keys()))
        w.writeheader()
        w.writerows(per_slice)
    print("Wrote", csv_path)

    # per-patient aggregation
    df_ps = pd.DataFrame(per_slice)
    per_patient_rows = []
    for (family, label), g in df_ps.groupby(["arm_family", "checkpoint_label"]):
        for pid, gg in g.groupby("patient_id"):
            per_patient_rows.append({
                "arm_family": family,
                "checkpoint_label": label,
                "patient_id": pid,
                "n_slices": len(gg),
                "l1_norm_body": float(gg["l1_norm_body"].mean()),
                "mae_body_hu": float(gg["mae_body_hu"].mean()),
                "psnr_body_db": float(gg["psnr_body_db"].mean()),
                "ssim_bgfilled": float(gg["ssim_bgfilled"].mean()),
                "contour_mae_sobel": float(gg["contour_mae_sobel"].mean()),
                "mae_outside_body_hu": float(gg["mae_outside_body_hu"].mean()),
            })
    df_pp = pd.DataFrame(per_patient_rows)
    df_pp.to_csv(os.path.join(OUT_DIR, "fold1_val_per_patient.csv"), index=False)

    # cohort summary (patient-balanced)
    cohort_rows = []
    for (family, label), g in df_pp.groupby(["arm_family", "checkpoint_label"]):
        cohort_rows.append({
            "arm_family": family,
            "checkpoint_label": label,
            "n_patients": g["patient_id"].nunique(),
            "l1_norm_body_mean": float(g["l1_norm_body"].mean()),
            "l1_norm_body_sd": float(g["l1_norm_body"].std(ddof=1)),
            "mae_body_hu_mean": float(g["mae_body_hu"].mean()),
            "psnr_body_db_mean": float(g["psnr_body_db"].mean()),
            "ssim_bgfilled_mean": float(g["ssim_bgfilled"].mean()),
            "contour_mae_sobel_mean": float(g["contour_mae_sobel"].mean()),
            "mae_outside_body_hu_mean": float(g["mae_outside_body_hu"].mean()),
        })
    df_cohort = pd.DataFrame(cohort_rows)
    df_cohort.to_csv(os.path.join(OUT_DIR, "fold1_val_cohort_summary.csv"), index=False)
    print("\n=== COHORT SUMMARY ===")
    print(df_cohort.to_string(index=False))

    # checkpoint selection
    sel_out = {}
    for family in ["P2", "P2+Sobel", "RED-CNN"]:
        fam_df = df_cohort[df_cohort["arm_family"] == family]
        # exclude? all labels
        best_idx = fam_df["l1_norm_body_mean"].idxmin()
        best_label = fam_df.loc[best_idx, "checkpoint_label"]
        # map label to path
        if family == "P2":
            path = p2_ckpts[best_label.replace("p2_", "")]
        elif family == "P2+Sobel":
            path = sobel_ckpts[best_label.replace("sobel_", "")]
        else:
            path = red_ckpts[best_label.replace("redcnn_", "")]
        sel_out[family] = {
            "selected_label": best_label,
            "selected_path": path,
            "selected_sha256": sha256_file(path),
            "val_l1_norm_body": float(fam_df.loc[best_idx, "l1_norm_body_mean"]),
            "all": {r["checkpoint_label"]: float(r["l1_norm_body_mean"]) for _, r in fam_df.iterrows()},
        }
    # NLM
    nlm_row = df_cohort[df_cohort["arm_family"] == "NLM"].iloc[0]
    sel_out["NLM"] = {"selected_label": "fixed", "selected_path": "N/A", "val_l1_norm_body": float(nlm_row["l1_norm_body_mean"])}

    with open(os.path.join(OUT_DIR, "checkpoint_selection_fold1.json"), "w") as f:
        json.dump(sel_out, f, indent=2)
    print("\n=== CHECKPOINT SELECTION ===")
    print(json.dumps(sel_out, indent=2))

    # dose-condition not applicable (real low-dose single condition)
    meta = {
        "fold_id": FOLD_ID,
        "val_patients": VAL_PATIENTS,
        "n_slices": len(rows),
        "dose_fraction_used_for_conditioning": DOSE_FRACTION,
        "note": "Real TCIA low-dose series used as input; dose_fraction=0.25 passed to P2/P2+Sobel conditioning.",
        "runtime_sec": time.time() - t0,
    }
    with open(os.path.join(OUT_DIR, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
