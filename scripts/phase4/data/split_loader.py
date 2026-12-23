"""
Local patient-split loader for MedRestore Gen.

Patient identifiers and cohort assignments are intentionally excluded from the
public repository. When running against an authorized local dataset, this
module reads split assignments from:
  1. Path in ``MEDRESTORE_PATIENT_SPLITS`` environment variable (CSV or JSON), or
  2. ``configs/phase4/local_patient_splits.json``, or
  3. ``datasets/manifests/patient_split.csv``.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, FrozenSet

DEFAULT_CSV_PATH = os.path.join("datasets", "manifests", "patient_split.csv")
DEFAULT_JSON_PATH = os.path.join("configs", "phase4", "local_patient_splits.json")
ENV_VAR = "MEDRESTORE_PATIENT_SPLITS"


def _load_from_csv(path: str) -> Dict[str, FrozenSet[str]]:
    splits: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pid = (row.get("patient_id") or "").strip()
            split = (row.get("split") or "").strip().lower()
            if split == "validation":
                split = "val"
            if pid and split in splits:
                splits[split].add(pid)
    return {k: frozenset(v) for k, v in splits.items()}


def _load_from_json(path: str) -> Dict[str, FrozenSet[str]]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        "train": frozenset(data.get("train", [])),
        "val": frozenset(data.get("val", data.get("validation", []))),
        "test": frozenset(data.get("test", [])),
    }


def load_local_patient_splits(required: bool = False) -> Dict[str, FrozenSet[str]]:
    """Return ``{'train': ..., 'val': ..., 'test': ...}`` frozensets from local config."""
    candidates = []
    env_path = os.environ.get(ENV_VAR)
    if env_path:
        candidates.append(env_path)
    candidates.extend([DEFAULT_JSON_PATH, DEFAULT_CSV_PATH])

    for path in candidates:
        if path and os.path.isfile(path):
            if path.lower().endswith(".json"):
                return _load_from_json(path)
            return _load_from_csv(path)

    if required:
        raise FileNotFoundError(
            "Local patient split manifest not found. Place 'patient_split.csv' in "
            "'datasets/manifests/' or set MEDRESTORE_PATIENT_SPLITS to run against an "
            "authorized local dataset."
        )
    return {"train": frozenset(), "val": frozenset(), "test": frozenset()}


def get_split_patients(split: str, required: bool = False) -> FrozenSet[str]:
    splits = load_local_patient_splits(required=required)
    key = "val" if split == "validation" else split
    return splits.get(key, frozenset())
