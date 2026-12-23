"""Stage 3F: definitive 50-slice manifest builder.

Reads the verified Stage 2B 50-slice selection (paired_slice_manifest.csv) and the
five-fold patient assignments, then produces a deterministic manifest with one row
per (patient, slice). No pixel data is loaded. The slice set is identical for all
four model arms by construction.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

FOLD_DETAILS_PATH = os.path.join(ROOT, "reports", "research_continuation", "stage3a", "fold_details.json")
PAIRED_MANIFEST_PATH = os.path.join(ROOT, "reports", "research_continuation", "paired_slice_manifest.csv")
FIVE_FOLD_PATH = os.path.join(ROOT, "reports", "research_continuation", "stage3a", "five_fold_patient_assignments.csv")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(output_path: str) -> pd.DataFrame:
    """Build and write the definitive 50-slice manifest. Returns the DataFrame."""
    with open(FOLD_DETAILS_PATH) as f:
        fold_details = json.load(f)

    patient_to_fold: Dict[str, int] = {}
    patient_to_role: Dict[str, str] = {}
    for fid, info in fold_details.items():
        for role in ("train", "val", "test"):
            for pid in info[role]:
                patient_to_fold[pid] = int(fid)
                patient_to_role[pid] = role

    scanner_map = {}
    if os.path.exists(FIVE_FOLD_PATH):
        ff = pd.read_csv(FIVE_FOLD_PATH)
        scanner_map = dict(zip(ff["patient_id"], ff["scanner_model"]))

    paired = pd.read_csv(PAIRED_MANIFEST_PATH)
    # Validate the 50-slice property.
    counts = paired.groupby("patient_id").size()
    if not (counts == 50).all():
        raise ValueError("paired_slice_manifest does not have 50 slices for every patient")

    rows: List[Dict] = []
    for _, r in paired.iterrows():
        pid = r["patient_id"]
        if pid not in patient_to_fold:
            raise ValueError(f"Patient {pid} not found in fold_details")
        rows.append({
            "patient_id": pid,
            "fold_id": patient_to_fold[pid],
            "fold_role": patient_to_role[pid],
            "scanner_model": scanner_map.get(pid, r.get("scanner_model", "")),
            "full_series_uid": r["full_series_uid"],
            "low_series_uid": r["low_series_uid"],
            "reference_image_path": str(r["full_file"]),
            "input_image_path": str(r["low_file"]),
            "slice_id": int(r["matched_pair_index"]),
            "slice_selection_index": int(r["slice_selection_index"]),
            "z_position_mm": float(r["z_position"]),
            "rows": int(r["full_rows"]),
            "cols": int(r["full_cols"]),
            "pixel_spacing": str(r["pixel_spacing"]),
            "slice_thickness_mm": float(r["slice_thickness"]),
            "dose_condition": "real_low_dose_tcIA",
            "pairing_status": str(r["qc_status"]),
            "geometry_verified": str(r["inclusion_reason"]),
            "tensor_slice_index": int(r["matched_pair_index"]),
            "shard_path": "",
        })

    df = pd.DataFrame(rows)
    # Determinism: sort.
    df = df.sort_values(["patient_id", "slice_id"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def verify_manifest(manifest_path: str) -> None:
    """Raise on any integrity violation."""
    df = pd.read_csv(manifest_path)
    required = ["patient_id", "fold_id", "fold_role", "scanner_model", "slice_id",
                "z_position_mm", "rows", "cols", "dose_condition"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    # 50 slices per patient
    counts = df.groupby("patient_id").size()
    if not (counts == 50).all():
        raise ValueError("Not all patients have 50 slices")
    # no role overlap per patient
    for pid, g in df.groupby("patient_id"):
        roles = set(g["fold_role"].unique())
        if len(roles) != 1:
            raise ValueError(f"Patient {pid} has multiple roles: {roles}")
    # consistent dimensions within patient
    for pid, g in df.groupby("patient_id"):
        if g["rows"].nunique() != 1 or g["cols"].nunique() != 1:
            raise ValueError(f"Patient {pid} has inconsistent dimensions")


if __name__ == "__main__":
    out = os.path.join(ROOT, "reports", "research_continuation", "stage3f",
                       "stage3f_50slice_manifest.csv")
    df = build_manifest(out)
    verify_manifest(out)
    print(f"Wrote {len(df)} rows to {out}")
    print(f"Patients: {df['patient_id'].nunique()}, slices/patient: {df.groupby('patient_id').size().unique()}")
