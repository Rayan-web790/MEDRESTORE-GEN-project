"""
MedRestore Gen - Phase 4.11.3 exact test inventory.

The expected slice inventory is taken from the authoritative dataset manifest
metadata, not from test shard contents. No test tensor is opened here.

Real test cohort:
  * <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>
  * 10 expected slice locations per patient
  * sim_dose_10pct (0.10) and sim_dose_25pct (0.25) for every slice
  * 100 unique (patient, slice, dose) records
"""

from __future__ import annotations

import csv
from collections import Counter
from typing import Iterable, Mapping, Optional, Sequence

from scripts.phase4.data.split_loader import get_split_patients

TEST_PATIENTS = tuple(sorted(get_split_patients("test", required=True)))
EXPECTED_TEST_SLICES: dict[str, tuple[int, ...]] = {}
EXPECTED_DOSES = {
    "sim_dose_10pct": 0.10,
    "sim_dose_25pct": 0.25,
}
EXPECTED_RECORD_COUNT = 100
EXPECTED_SPLIT = "test"
FORBIDDEN_PATIENTS = frozenset(get_split_patients("train", required=True) | get_split_patients("val", required=True))


class InventoryError(ValueError):
    """Raised when the test inventory is incomplete, duplicated, or unexpected."""

    __test__ = False


def sample_key(patient_id: str, slice_index: int, dose_condition: str) -> tuple:
    return (str(patient_id), int(slice_index), str(dose_condition))


def _as_mapping(row) -> Mapping:
    if isinstance(row, Mapping):
        return row
    raise TypeError("inventory rows must be mappings; got %r" % type(row))


def validate_test_inventory(
    rows: Iterable[Mapping],
    expected_patients: Sequence[str] = TEST_PATIENTS,
    expected_slices: Optional[Mapping[str, Sequence[int]]] = None,
    expected_doses: Optional[Mapping[str, float]] = None,
    expected_count: int = EXPECTED_RECORD_COUNT,
    require_split: str = EXPECTED_SPLIT,
    forbidden_patients: Sequence[str] = tuple(FORBIDDEN_PATIENTS),
) -> dict:
    """Validate the exact test inventory. Fails closed on any deviation."""
    expected_slices = expected_slices or EXPECTED_TEST_SLICES
    expected_doses = expected_doses or EXPECTED_DOSES
    expected_patients = tuple(str(p) for p in expected_patients)
    expected_patient_set = frozenset(expected_patients)
    expected_slice_map = {
        str(p): frozenset(int(s) for s in expected_slices[str(p)])
        for p in expected_patients
    }
    expected_dose_set = frozenset(expected_doses)
    forbidden = frozenset(str(p) for p in forbidden_patients)

    items = [_as_mapping(r) for r in rows]
    if not items:
        raise InventoryError("empty test inventory")

    seen_keys = {}
    seen_sample_ids = {}
    patients = set()
    patient_slices = {p: set() for p in expected_patients}
    patient_doses = {p: set() for p in expected_patients}

    for i, row in enumerate(items):
        for field in ("patient_id", "slice_index", "dose_condition", "split"):
            if field not in row:
                raise InventoryError("row %d missing field %s" % (i, field))
        pid = str(row["patient_id"])
        try:
            sl = int(row["slice_index"])
        except Exception as exc:
            raise InventoryError("row %d invalid slice_index: %r" % (i, row["slice_index"])) from exc
        dose = str(row["dose_condition"])
        split = str(row["split"])

        if split != require_split:
            raise InventoryError("row %d split=%r, expected %r" % (i, split, require_split))
        if pid in forbidden:
            raise InventoryError("row %d uses forbidden train/val patient %s" % (i, pid))
        if pid not in expected_patient_set:
            raise InventoryError("row %d unexpected patient %s" % (i, pid))
        if sl not in expected_slice_map[pid]:
            raise InventoryError("row %d patient %s unexpected slice %d" % (i, pid, sl))
        if dose not in expected_dose_set:
            raise InventoryError("row %d patient %s unexpected dose %r" % (i, pid, dose))

        if "dose_fraction" in row:
            try:
                frac = float(row["dose_fraction"])
            except Exception as exc:
                raise InventoryError("row %d invalid dose_fraction" % i) from exc
            if abs(frac - float(expected_doses[dose])) > 1e-9:
                raise InventoryError(
                    "row %d dose %s fraction %s != %s"
                    % (i, dose, frac, expected_doses[dose]))

        key = sample_key(pid, sl, dose)
        if key in seen_keys:
            raise InventoryError("duplicate composite key %s at rows %d and %d"
                                 % (key, seen_keys[key], i))
        seen_keys[key] = i
        patients.add(pid)
        patient_slices[pid].add(sl)
        patient_doses[pid].add(dose)

        if "sample_id" in row:
            sid = str(row["sample_id"])
            if sid in seen_sample_ids:
                raise InventoryError("duplicate sample_id %s" % sid)
            seen_sample_ids[sid] = i

    missing_patients = expected_patient_set - patients
    extra_patients = patients - expected_patient_set
    if missing_patients or extra_patients:
        raise InventoryError("patient set mismatch: missing=%s extra=%s"
                             % (sorted(missing_patients), sorted(extra_patients)))

    for pid in expected_patients:
        if patient_slices[pid] != expected_slice_map[pid]:
            raise InventoryError(
                "patient %s slice set mismatch: missing=%s extra=%s"
                % (pid,
                   sorted(expected_slice_map[pid] - patient_slices[pid]),
                   sorted(patient_slices[pid] - expected_slice_map[pid])))
        if patient_doses[pid] != expected_dose_set:
            raise InventoryError(
                "patient %s dose set mismatch: %s"
                % (pid, sorted(patient_doses[pid])))

    if len(seen_keys) != expected_count:
        raise InventoryError("expected %d unique records; got %d"
                             % (expected_count, len(seen_keys)))

    expected_keys = {
        sample_key(pid, sl, dose)
        for pid in expected_patients
        for sl in expected_slice_map[pid]
        for dose in expected_dose_set
    }
    if set(seen_keys) != expected_keys:
        raise InventoryError("inventory keys do not equal the expected product set")

    counts = Counter(k[0] for k in seen_keys)
    return {
        "n_records": len(seen_keys),
        "patients": tuple(sorted(patients)),
        "patient_record_counts": dict(sorted(counts.items())),
        "doses": tuple(sorted(expected_dose_set)),
        "sample_keys": tuple(sorted(seen_keys)),
        "sample_ids": tuple(sorted(seen_sample_ids)),
        "n_unique_sample_ids": len(seen_sample_ids),
        "split": require_split,
    }


def stable_sample_seed_map(rows: Iterable[Mapping], base_seed: int = 42) -> dict:
    """Deterministic seed per composite key, independent of iteration order.

    Keys are sorted by (patient_id, slice_index, dose_condition), then assigned
    base_seed + index. All arms use the same mapping.
    """
    keys = sorted({
        sample_key(str(r["patient_id"]), int(r["slice_index"]), str(r["dose_condition"]))
        for r in (_as_mapping(x) for x in rows)
    })
    return {key: int(base_seed) + i for i, key in enumerate(keys)}


def inventory_index(rows: Iterable[Mapping]) -> dict:
    """Map each composite key to its unique manifest row, failing on duplicates."""
    out = {}
    for row in rows:
        key = sample_key(str(row["patient_id"]), int(row["slice_index"]),
                         str(row["dose_condition"]))
        if key in out:
            raise InventoryError("duplicate composite key %s" % (key,))
        out[key] = row
    return out


def load_manifest_csv(path: str) -> list:
    """Load manifest metadata only (CSV rows), never tensor contents."""
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
