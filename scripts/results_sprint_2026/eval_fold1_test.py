"""Workstream 1 (test): evaluate selected Fold 1 checkpoints once on held-out test patients.

Official test patients per frozen protocol: <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>.
Uses the Stage 3F 50-slice manifest (real TCIA low-dose series).
Selected checkpoints from fold1 validation selection.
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
OUT_DIR = "experiments/results_sprint_2026/fold1_test_evaluation"
TEST_PATIENTS = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]
DOSE_FRACTION = 0.25
HU_MIN, HU_MAX = -1000.0, 1500.0

P2_CKPT = "experiments/cv_2026/fold_1/p2/checkpoint_step_3125.pt"
SOBEL_CKPT = "experiments/cv_2026/fold_1/p2_sobel/checkpoint_step_3125.pt"
REDCNN_CKPT = "experiments/cv_2026/fold_1/redcnn/checkpoints/checkpoint_step_9375.pt"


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
    return norm


def load_rows():
    df = pd.read_csv(MANIFEST)
    df = df[df["patient_id"].isin(TEST_PATIENTS)].copy()
    return df


def make_rows_list(df):
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "patient_id": str(r["patient_id"]),
            "slice_id": int(r["slice_id"]),
            "full_path": str(r["reference_image_path"]),
            "low_path": str(r["input_image_path"]),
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
    cm = corrected_restoration_metrics(pred_norm, ref_norm, body_mask=bm)
    if bm.any():
        l1n = compute_l1(pred_norm, ref_norm, bm)
        l1h = compute_l1(pred_hu, ref_hu, bm)
        psnr = compute_psnr(pred_norm, ref_norm, bm)
        ssimbg = compute_ssim_bgfilled(pred_norm, ref_norm, bm)
    else:
        l1n = float("nan"); l1h = float("nan"); psnr = float("nan"); ssimbg = float("nan")
    return {
        "l1_norm_body": l1n,
        "mae_body_hu": l1h,
        "psnr_body_db": psnr,
        "ssim_bgfilled": ssimbg,
        "ssim_body_windowed": cm.get("ssim_body_windowed"),
        "contour_mae_sobel": cm.get("contour_mae_sobel"),
        "mae_outside_body_hu": cm.get("mae_outside_body_hu"),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_rows()
    rows = make_rows_list(df)
    print(f"Loaded {len(rows)} test slices across {len(set(r['patient_id'] for r in rows))} patients")

    data = []
    for r in rows:
        ref_norm = load_dicom_norm(r["full_path"])
        noisy_norm = load_dicom_norm(r["low_path"])
        data.append((r, ref_norm, noisy_norm))

    arms = [
        ("NLM", "nlm", None, "nlm"),
        ("P2", "p2_step_3125", P2_CKPT, "p2"),
        ("P2+Sobel", "sobel_step_3125", SOBEL_CKPT, "sobel"),
        ("RED-CNN", "redcnn_step_9375", REDCNN_CKPT, "redcnn"),
    ]

    per_slice = []
    t0 = time.time()
    for family, label, ckpt, kind in arms:
        print(f"\n=== {family} {label} ===", flush=True)
        ta = time.time()
        for (r, ref_norm, noisy_norm) in data:
            if family == "NLM":
                pred = eval_nlm(noisy_norm)
            elif kind == "p2" or kind == "sobel":
                pred = run_p2(ckpt, noisy_norm)
            else:
                pred = run_redcnn(ckpt, noisy_norm)
            m = compute_metrics(pred, ref_norm)
            per_slice.append({
                "patient_id": r["patient_id"],
                "slice_id": r["slice_id"],
                "arm_family": family,
                "checkpoint_label": label,
                "checkpoint_path": ckpt if ckpt else "N/A",
                **m,
            })
        print(f"  done {len(data)} slices in {time.time()-ta:.1f}s", flush=True)

    csv_path = os.path.join(OUT_DIR, "fold1_test_per_slice.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_slice[0].keys()))
        w.writeheader()
        w.writerows(per_slice)
    print("Wrote", csv_path)

    df_ps = pd.DataFrame(per_slice)
    per_patient_rows = []
    for (family, label), g in df_ps.groupby(["arm_family", "checkpoint_label"]):
        for pid, gg in g.groupby("patient_id"):
            per_patient_rows.append({
                "arm_family": family,
                "checkpoint_label": label,
                "patient_id": pid,
                "n_slices": len(gg),
                "l1_norm_body": float(np.nanmean(gg["l1_norm_body"])),
                "mae_body_hu": float(np.nanmean(gg["mae_body_hu"])),
                "psnr_body_db": float(np.nanmean(gg["psnr_body_db"])),
                "ssim_bgfilled": float(np.nanmean(gg["ssim_bgfilled"])),
                "contour_mae_sobel": float(np.nanmean(gg["contour_mae_sobel"])),
                "mae_outside_body_hu": float(np.nanmean(gg["mae_outside_body_hu"])),
            })
    df_pp = pd.DataFrame(per_patient_rows)
    df_pp.to_csv(os.path.join(OUT_DIR, "fold1_test_per_patient.csv"), index=False)

    cohort_rows = []
    for (family, label), g in df_pp.groupby(["arm_family", "checkpoint_label"]):
        cohort_rows.append({
            "arm_family": family,
            "checkpoint_label": label,
            "n_patients": g["patient_id"].nunique(),
            "l1_norm_body_mean": float(np.nanmean(g["l1_norm_body"])),
            "l1_norm_body_sd": float(np.nanstd(g["l1_norm_body"], ddof=1)),
            "mae_body_hu_mean": float(np.nanmean(g["mae_body_hu"])),
            "psnr_body_db_mean": float(np.nanmean(g["psnr_body_db"])),
            "ssim_bgfilled_mean": float(np.nanmean(g["ssim_bgfilled"])),
            "contour_mae_sobel_mean": float(np.nanmean(g["contour_mae_sobel"])),
            "mae_outside_body_hu_mean": float(np.nanmean(g["mae_outside_body_hu"])),
        })
    df_cohort = pd.DataFrame(cohort_rows)
    df_cohort.to_csv(os.path.join(OUT_DIR, "fold1_test_cohort_summary.csv"), index=False)
    print("\n=== TEST COHORT SUMMARY ===")
    print(df_cohort.to_string(index=False))

    manifest = {
        "test_patients": TEST_PATIENTS,
        "arms": [{"family": a[0], "label": a[1], "checkpoint": a[2], "sha256": sha256_file(a[2]) if a[2] else None} for a in arms],
        "dose_fraction_used": DOSE_FRACTION,
        "runtime_sec": time.time() - t0,
    }
    with open(os.path.join(OUT_DIR, "test_run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
