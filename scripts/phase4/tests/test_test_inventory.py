"""Synthetic tests for exact test-inventory validation and seed mapping."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.test_inventory import (
    InventoryError,
    inventory_index,
    sample_key,
    stable_sample_seed_map,
    validate_test_inventory,
)

PATIENTS = ("FAKE01", "FAKE02")
SLICES = {"FAKE01": (1, 2), "FAKE02": (3, 4)}
DOSES = {"dose_a": 0.10, "dose_b": 0.25}
COUNT = 8


def _rows():
    return [
        {"sample_id": "%s_%s_%s" % (p, s, d), "patient_id": p,
         "slice_index": s, "dose_condition": d, "dose_fraction": frac,
         "split": "test"}
        for p in PATIENTS for s in SLICES[p] for d, frac in DOSES.items()
    ]


def _validate(rows):
    return validate_test_inventory(
        rows, expected_patients=PATIENTS, expected_slices=SLICES,
        expected_doses=DOSES, expected_count=COUNT)


def test_exact_inventory_accepts_complete_product():
    report = _validate(_rows())
    assert report["n_records"] == 8
    assert report["patients"] == PATIENTS
    assert report["patient_record_counts"] == {"FAKE01": 4, "FAKE02": 4}


def test_missing_record_rejected():
    with pytest.raises(InventoryError):
        _validate(_rows()[:-1])


def test_duplicate_record_rejected():
    rows = _rows()
    rows[-1] = dict(rows[0])
    with pytest.raises(InventoryError):
        _validate(rows)


def test_extra_record_rejected():
    rows = _rows() + [dict(_rows()[0], sample_id="EXTRA", slice_index=99)]
    with pytest.raises(InventoryError):
        _validate(rows)


def test_wrong_dose_rejected():
    rows = _rows()
    rows[0]["dose_condition"] = "wrong_dose"
    with pytest.raises(InventoryError):
        _validate(rows)


def test_wrong_slice_rejected():
    rows = _rows()
    rows[0]["slice_index"] = 999
    with pytest.raises(InventoryError):
        _validate(rows)


def test_wrong_split_rejected():
    rows = _rows()
    rows[0]["split"] = "val"
    with pytest.raises(InventoryError):
        _validate(rows)


def test_wrong_patient_rejected():
    rows = _rows()
    rows[0]["patient_id"] = "OTHER"
    with pytest.raises(InventoryError):
        _validate(rows)


def test_duplicate_sample_id_rejected():
    rows = _rows()
    rows[1]["sample_id"] = rows[0]["sample_id"]
    with pytest.raises(InventoryError):
        _validate(rows)


def test_seed_map_is_deterministic_and_order_independent():
    rows = _rows()
    a = stable_sample_seed_map(rows, base_seed=42)
    b = stable_sample_seed_map(list(reversed(rows)), base_seed=42)
    assert a == b
    assert sorted(a.values()) == list(range(42, 42 + COUNT))
    assert a[sample_key("FAKE01", 1, "dose_a")] == 42


def test_inventory_index_rejects_duplicate_keys():
    rows = _rows()
    with pytest.raises(InventoryError):
        inventory_index(rows + [dict(rows[0])])
