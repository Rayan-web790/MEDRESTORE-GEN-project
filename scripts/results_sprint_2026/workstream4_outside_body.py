"""Workstream 4: outside-body HU discrepancy investigation."""
from __future__ import annotations
import os, sys, hashlib
import numpy as np
import pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pydicom
MANIFEST = "reports/research_continuation/paired_slice_manifest.csv"
OUT_DIR = "experiments/results_sprint_2026/workstream4_outside_body"
os.makedirs(OUT_DIR, exist_ok=True)

def load_hu(rel):
    path = os.path.join(ROOT, rel.replace("\\","/"))
    ds = pydicom.dcmread(path)
    stored = np.asarray(ds.pixel_array)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", -1024.0))
    return stored.astype(np.float32)*np.float32(slope)+np.float32(intercept)

df = pd.read_csv(MANIFEST)
rows = []
for pid, g in df.groupby("patient_id"):
    scanner = g["scanner_model"].iloc[0]
    # sample up to 5 slices for speed
    gg = g.sample(n=min(5, len(g)), random_state=42)
    diffs_outside = []; diffs_body = []; diffs_all = []
    n_outside = 0; n_body = 0
    for _, r in gg.iterrows():
        full_hu = load_hu(r["full_file"])
        low_hu = load_hu(r["low_file"])
        diff = full_hu - low_hu
        outside = full_hu <= -900
        body = full_hu > -900
        diffs_outside.append(diff[outside])
        diffs_body.append(diff[body])
        diffs_all.append(diff.ravel())
        n_outside += int(outside.sum())
        n_body += int(body.sum())
    do = np.concatenate(diffs_outside) if diffs_outside else np.array([])
    db = np.concatenate(diffs_body) if diffs_body else np.array([])
    da = np.concatenate(diffs_all) if diffs_all else np.array([])
    rows.append({
        "patient_id": pid,
        "scanner_model": scanner,
        "n_slices_sampled": len(gg),
        "outside_pixels": int(do.size),
        "body_pixels": int(db.size),
        "outside_mean_diff_hu": float(np.mean(do)) if do.size else float("nan"),
        "outside_median_diff_hu": float(np.median(do)) if do.size else float("nan"),
        "outside_std_diff_hu": float(np.std(do)) if do.size else float("nan"),
        "body_mean_diff_hu": float(np.mean(db)) if db.size else float("nan"),
        "body_median_diff_hu": float(np.median(db)) if db.size else float("nan"),
        "all_mean_diff_hu": float(np.mean(da)) if da.size else float("nan"),
        "outside_frac_pixels": float(do.size/(do.size+db.size)) if (do.size+db.size)>0 else float("nan"),
    })

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT_DIR, "per_patient_outside_body.csv"), index=False)

# scanner summary
scanner_summary = out.groupby("scanner_model").agg(
    n_patients=("patient_id","nunique"),
    outside_mean_diff_hu=("outside_mean_diff_hu","mean"),
    outside_std_diff_hu=("outside_std_diff_hu","mean"),
    body_mean_diff_hu=("body_mean_diff_hu","mean"),
    all_mean_diff_hu=("all_mean_diff_hu","mean"),
).reset_index()
scanner_summary.to_csv(os.path.join(OUT_DIR, "scanner_summary.csv"), index=False)
print(scanner_summary.to_string(index=False))
print("\nOverall outside mean diff:", out["outside_mean_diff_hu"].mean())
print("Overall body mean diff:", out["body_mean_diff_hu"].mean())
print("N patients:", len(out))
out.head()
