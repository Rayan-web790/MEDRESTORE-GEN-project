"""Evaluate one CV fold on the Stage 3F 50-slice validation set.

Usage example:
python scripts/results_sprint_2026/eval_fold_cv.py --fold 2 \
  --val-patients <LOCAL_PATIENT_ID>,<LOCAL_PATIENT_ID>,<LOCAL_PATIENT_ID>,<LOCAL_PATIENT_ID>,<LOCAL_PATIENT_ID> \
  --p2-dir experiments/cv_2026/fold_2/p2 \
  --sobel-dir experiments/cv_2026/fold_2/p2_sobel \
  --redcnn-dir experiments/cv_2026/fold_2/redcnn/checkpoints \
  --out-dir experiments/results_sprint_2026/fold2_50slice_validation
"""
from __future__ import annotations

import argparse
import csv
import glob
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
)
from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics

MANIFEST = "reports/research_continuation/stage3f/stage3f_50slice_manifest.csv"
HU_MIN, HU_MAX = -1000.0, 1500.0
DOSE_FRACTION = 0.25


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


def load_rows(val_patients):
    df = pd.read_csv(MANIFEST)
    df = df[df["patient_id"].isin(val_patients)].copy()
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
    l1_norm = compute_l1(pred_norm, ref_norm, bm)
    l1_hu = compute_l1(pred_hu, ref_hu, bm)
    psnr = compute_psnr(pred_norm, ref_norm, bm)
    ssim_bg = compute_ssim_bgfilled(pred_norm, ref_norm, bm)
    cm = corrected_restoration_metrics(pred_norm, ref_norm, body_mask=bm)
    return {
        "l1_norm_body": float(l1_norm),
        "mae_body_hu": float(l1_hu),
        "psnr_body_db": float(psnr),
        "ssim_bgfilled": float(ssim_bg),
        "ssim_body_windowed": cm.get("ssim_body_windowed"),
        "contour_mae_sobel": cm.get("contour_mae_sobel"),
        "mae_outside_body_hu": cm.get("mae_outside_body_hu"),
    }


def discover_ckpts(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "checkpoint_step_*.pt"))):
        label = "step_" + os.path.basename(p).replace("checkpoint_step_", "").replace(".pt", "")
        out[label] = p
    for name in ["best", "latest"]:
        p = os.path.join(d, name + "_checkpoint.pt")
        if os.path.isfile(p):
            out[name] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--val-patients", required=True)
    ap.add_argument("--p2-dir", required=True)
    ap.add_argument("--sobel-dir", required=True)
    ap.add_argument("--redcnn-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    val_patients = [x.strip() for x in args.val_patients.split(",") if x.strip()]
    rows = load_rows(val_patients)
    data = []
    for r in rows:
        ref_norm = load_dicom_norm(r["full_path"])
        noisy_norm = load_dicom_norm(r["low_path"])
        data.append((r, ref_norm, noisy_norm))
    print(f"Fold {args.fold}: {len(rows)} slices, {len(val_patients)} patients", flush=True)

    p2_ckpts = discover_ckpts(args.p2_dir)
    sobel_ckpts = discover_ckpts(args.sobel_dir)
    red_ckpts = discover_ckpts(args.redcnn_dir)

    arms = [("NLM", "nlm", None, "nlm")]
    for label, path in p2_ckpts.items():
        arms.append(("P2", f"p2_{label}", path, "p2"))
    for label, path in sobel_ckpts.items():
        arms.append(("P2+Sobel", f"sobel_{label}", path, "sobel"))
    for label, path in red_ckpts.items():
        arms.append(("RED-CNN", f"redcnn_{label}", path, "redcnn"))

    per_slice = []
    selection = {"P2": {}, "P2+Sobel": {}, "RED-CNN": {}}
    t0 = time.time()
    for ai, (family, label, ckpt, kind) in enumerate(arms):
        print(f"\n=== Arm {ai+1}/{len(arms)}: {family} {label} ===", flush=True)
        ta = time.time()
        for r, ref_norm, noisy_norm in data:
            if family == "NLM":
                pred = eval_nlm(noisy_norm)
            elif kind in ("p2", "sobel"):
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
        if family in selection:
            selection[family].setdefault(label, None)
        print(f"  done {len(data)} slices in {time.time()-ta:.1f}s", flush=True)

    csv_path = os.path.join(args.out_dir, f"fold{args.fold}_val_per_slice.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_slice[0].keys()))
        w.writeheader()
        w.writerows(per_slice)
    print("Wrote", csv_path, flush=True)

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
    df_pp.to_csv(os.path.join(args.out_dir, f"fold{args.fold}_val_per_patient.csv"), index=False)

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
    df_cohort.to_csv(os.path.join(args.out_dir, f"fold{args.fold}_val_cohort_summary.csv"), index=False)
    print("\n=== COHORT SUMMARY ===")
    print(df_cohort.to_string(index=False))

    sel_out = {}
    for family, ckpts in [("P2", p2_ckpts), ("P2+Sobel", sobel_ckpts), ("RED-CNN", red_ckpts)]:
        fam_df = df_cohort[df_cohort["arm_family"] == family]
        best_idx = fam_df["l1_norm_body_mean"].idxmin()
        best_label = fam_df.loc[best_idx, "checkpoint_label"]
        short = best_label.replace("p2_", "").replace("sobel_", "").replace("redcnn_", "")
        path = ckpts[short]
        sel_out[family] = {
            "selected_label": best_label,
            "selected_path": path,
            "selected_sha256": sha256_file(path),
            "val_l1_norm_body": float(fam_df.loc[best_idx, "l1_norm_body_mean"]),
            "all": {r["checkpoint_label"]: float(r["l1_norm_body_mean"]) for _, r in fam_df.iterrows()},
        }
    nlm_row = df_cohort[df_cohort["arm_family"] == "NLM"].iloc[0]
    sel_out["NLM"] = {"selected_label": "fixed", "selected_path": "N/A",
                      "val_l1_norm_body": float(nlm_row["l1_norm_body_mean"])}
    with open(os.path.join(args.out_dir, f"checkpoint_selection_fold{args.fold}.json"), "w") as f:
        json.dump(sel_out, f, indent=2)
    print("\n=== CHECKPOINT SELECTION ===")
    print(json.dumps(sel_out, indent=2))

    meta = {
        "fold_id": args.fold,
        "val_patients": val_patients,
        "n_slices": len(rows),
        "dose_fraction_used_for_conditioning": DOSE_FRACTION,
        "runtime_sec": time.time() - t0,
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
