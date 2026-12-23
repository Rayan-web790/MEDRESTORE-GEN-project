"""
Local patient-split loader for MedRestore Gen.

Patient identifiers and cohort assignments are intentionally excluded from the
public repository. When running against an authorized local dataset, this
module reads split assignments from:
  1. Path in ``MEDRESTORE_PATIENT_SPLITS`` environment variable (CSV or JSON), or
  2. ``configs/phase4/local_patient_splits.json``, or
  3. ``datasets/manifests/patient_split.csv``.

By default, loading fails closed (raises FileNotFoundError / ValueError) if the
private split configuration is absent, incomplete, empty, or has overlapping
patient assignments across train/val/test.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, FrozenSet

DEFAULT_CSV_PATH = os.path.join("datasets", "manifests", "patient_split.csv")
DEFAULT_JSON_PATH = os.path.join("configs", "phase4", "local_patient_splits.json")
ENV_VAR = "MEDRESTORE_PATIENT_SPLITS"


class SplitConfigurationError(ValueError):
    """Raised when private patient-split configuration is incomplete or invalid."""


def _load_from_csv(path: str) -> Dict[str, FrozenSet[str]]:
    splits: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "patient_id" not in reader.fieldnames or "split" not in reader.fieldnames:
            raise SplitConfigurationError(
                f"Split CSV '{path}' must contain 'patient_id' and 'split' columns."
            )
        for row in reader:
            pid = (row.get("patient_id") or "").strip()
            split = (row.get("split") or "").strip().lower()
            if split == "validation":
                split = "val"
            if not pid:
                continue
            if split not in splits:
                raise SplitConfigurationError(
                    f"Unsupported split label '{split}' in '{path}'."
                )
            splits[split].add(pid)
    return {k: frozenset(v) for k, v in splits.items()}


def _load_from_json(path: str) -> Dict[str, FrozenSet[str]]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise SplitConfigurationError(f"Split JSON '{path}' must be a JSON object.")
    return {
        "train": frozenset(str(x).strip() for x in data.get("train", []) if str(x).strip()),
        "val": frozenset(
            str(x).strip() for x in data.get("val", data.get("validation", [])) if str(x).strip()
        ),
        "test": frozenset(str(x).strip() for x in data.get("test", []) if str(x).strip()),
    }


def validate_splits(splits: Dict[str, FrozenSet[str]], source: str = "<splits>") -> None:
    """Validate that train, val, and test exist, are non-empty, and are mutually exclusive."""
    for name in ("train", "val", "test"):
        if name not in splits or not splits[name]:
            raise SplitConfigurationError(
                f"Private split '{name}' is missing or empty in '{source}'."
            )

    tv_overlap = splits["train"] & splits["val"]
    tt_overlap = splits["train"] & splits["test"]
    vt_overlap = splits["val"] & splits["test"]
    if tv_overlap or tt_overlap or vt_overlap:
        raise SplitConfigurationError(
            "Patient splits are not mutually exclusive "
            f"(overlaps: train/val={len(tv_overlap)}, "
            f"train/test={len(tt_overlap)}, val/test={len(vt_overlap)})."
        )


def load_local_patient_splits(required: bool = True) -> Dict[str, FrozenSet[str]]:
    """Return validated ``{'train': ..., 'val': ..., 'test': ...}`` frozensets."""
    candidates = []
    env_path = os.environ.get(ENV_VAR)
    if env_path:
        candidates.append(env_path)
    candidates.extend([DEFAULT_JSON_PATH, DEFAULT_CSV_PATH])

    for path in candidates:
        if path and os.path.isfile(path):
            splits = _load_from_json(path) if path.lower().endswith(".json") else _load_from_csv(path)
            validate_splits(splits, source=path)
            return splits

    if required:
        raise FileNotFoundError(
            "Private patient-split configuration not found. Place 'patient_split.csv' in "
            "'datasets/manifests/', create 'configs/phase4/local_patient_splits.json', or set "
            "MEDRESTORE_PATIENT_SPLITS before running training or evaluation."
        )
    return {"train": frozenset(), "val": frozenset(), "test": frozenset()}


def get_split_patients(split: str, required: bool = True) -> FrozenSet[str]:
    splits = load_local_patient_splits(required=required)
    key = "val" if split == "validation" else split
    if key not in splits:
        raise SplitConfigurationError(f"Unknown split '{split}'. Expected 'train', 'val', or 'test'.")
    return splits[key]
