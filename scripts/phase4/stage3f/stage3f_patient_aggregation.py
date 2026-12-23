"""Stage 3F: patient-level aggregation.

Slices are repeated measurements; the patient is the independent statistical
unit. Per-slice measurements are retained; per-patient means are computed
first; cohort summaries aggregate across patients only.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

REQUIRED_SLICE_COLUMNS = ["model", "fold", "patient_id", "dose_condition",
                          "slice_id", "n_valid_pixels", "l1"]


def validate_slice_frame(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_SLICE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Slice frame missing columns: {missing}")
    if df.empty:
        raise ValueError("Slice frame is empty")
    # dose condition validity
    from scripts.phase4.stage3f.stage3f_shared_evaluator import VALID_DOSE_CONDITIONS
    bad = set(df["dose_condition"].unique()) - VALID_DOSE_CONDITIONS
    if bad:
        raise ValueError(f"Unexpected dose conditions: {sorted(bad)}")
    # no NaN in l1
    if df["l1"].isna().any():
        raise ValueError("NaN L1 values in slice frame")


def aggregate_per_patient(slice_df: pd.DataFrame,
                         metric_columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Aggregate per-slice measurements to one row per (model, fold, patient, dose).

    Returns columns: model, fold, patient_id, dose_condition, slice_count,
    n_valid_pixels, mean_l1, and mean_<metric> for each extra metric present.
    """
    validate_slice_frame(slice_df)
    if metric_columns is None:
        metric_columns = [c for c in ("psnr", "ssim", "l1_hu", "mae_body_hu")
                          if c in slice_df.columns]

    group_cols = ["model", "fold", "patient_id", "dose_condition"]
    agg = {"slice_id": "count", "n_valid_pixels": "sum", "l1": "mean"}
    for m in metric_columns:
        if m in slice_df.columns and m not in ("l1",):
            agg[m] = "mean"
    g = slice_df.groupby(group_cols, dropna=False).agg(agg).reset_index()
    g = g.rename(columns={"slice_id": "slice_count", "l1": "mean_l1"})
    for m in metric_columns:
        if m in g.columns:
            g = g.rename(columns={m: f"mean_{m}"})
    # ensure n_valid_pixels int
    g["n_valid_pixels"] = g["n_valid_pixels"].astype(int)
    g["slice_count"] = g["slice_count"].astype(int)
    return g.sort_values(group_cols).reset_index(drop=True)


def aggregate_cohort(patient_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-patient results to cohort level (patient is the unit).

    Returns one row per (model, fold, dose_condition) with n_patients,
    mean/std of mean_l1 and any mean_* metric across patients.
    """
    if patient_df.empty:
        raise ValueError("Patient frame is empty")
    group_cols = ["model", "fold", "dose_condition"]
    metric_cols = [c for c in patient_df.columns if c.startswith("mean_")]
    agg_dict = {"patient_id": "nunique"}
    for m in metric_cols:
        agg_dict[m] = ["mean", "std"]
    g = patient_df.groupby(group_cols, dropna=False).agg(agg_dict)
    # flatten
    flat_cols = []
    for c in g.columns:
        if isinstance(c, tuple):
            flat_cols.append("_".join([str(x) for x in c if x]))
        else:
            flat_cols.append(str(c))
    g.columns = flat_cols
    g = g.rename(columns={"patient_id_nunique": "n_patients"})
    g = g.reset_index()
    return g.sort_values(group_cols).reset_index(drop=True)


def check_identical_inputs_across_arms(slice_frames: Iterable[pd.DataFrame]) -> None:
    """Raise if different model arms receive different evaluation inputs.

    Compares the set of (patient_id, slice_id, dose_condition) keys and shapes.
    """
    frames = list(slice_frames)
    if len(frames) < 2:
        return
    key_sets = []
    for f in frames:
        keys = set(zip(f["patient_id"], f["slice_id"], f["dose_condition"]))
        key_sets.append(keys)
    for i in range(1, len(key_sets)):
        if key_sets[i] != key_sets[0]:
            raise ValueError(f"Arm {i} evaluation input keys differ from arm 0")
    # shape consistency
    shapes = set()
    for f in frames:
        if "shape" in f.columns:
            shapes.update(f["shape"].astype(str).unique().tolist())
    if len(shapes) > 1:
        raise ValueError(f"Inconsistent spatial supports across arms: {shapes}")


def check_patient_role_leakage(fold_assignments: dict) -> None:
    """Raise if any patient appears in more than one role within or across folds."""
    seen = {}
    for fid, info in fold_assignments.items():
        for role in ("train", "val", "test"):
            for pid in info.get(role, []):
                if pid in seen and seen[pid] != (fid, role):
                    raise ValueError(f"Patient {pid} appears in multiple roles/folds: {seen[pid]} and ({fid},{role})")
                seen[pid] = (fid, role)


def check_no_missing_patients(manifest_df, fold_assignments: dict) -> None:
    manifest_patients = set(manifest_df["patient_id"].unique())
    all_patients = set()
    for info in fold_assignments.values():
        for role in ("train", "val", "test"):
            all_patients.update(info.get(role, []))
    missing = all_patients - manifest_patients
    if missing:
        raise ValueError(f"Patients missing from manifest: {sorted(missing)}")