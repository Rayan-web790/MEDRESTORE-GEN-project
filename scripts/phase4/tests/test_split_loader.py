"""Unit tests for private patient-split loader (synthetic data only)."""

import json
import os
import pytest

from scripts.phase4.data.split_loader import (
    SplitConfigurationError,
    get_split_patients,
    load_local_patient_splits,
    validate_splits,
)


def test_fail_closed_when_absent(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MEDRESTORE_PATIENT_SPLITS", raising=False)
    with pytest.raises(FileNotFoundError):
        load_local_patient_splits(required=True)


def test_validate_rejects_empty_split():
    with pytest.raises(SplitConfigurationError):
        validate_splits(
            {"train": frozenset({"SUBJ_A"}), "val": frozenset(), "test": frozenset({"SUBJ_B"})},
            source="unit_test",
        )


def test_validate_rejects_overlapping_splits():
    with pytest.raises(SplitConfigurationError):
        validate_splits(
            {"train": frozenset({"SUBJ_A"}), "val": frozenset({"SUBJ_A"}), "test": frozenset({"SUBJ_B"})},
            source="unit_test",
        )


def test_load_valid_csv_via_env(monkeypatch, tmp_path):
    csv_path = tmp_path / "splits.csv"
    csv_path.write_text(
        "patient_id,split\nSUBJ_01,train\nSUBJ_02,val\nSUBJ_03,test\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MEDRESTORE_PATIENT_SPLITS", str(csv_path))
    splits = load_local_patient_splits(required=True)
    assert splits["train"] == frozenset({"SUBJ_01"})
    assert splits["val"] == frozenset({"SUBJ_02"})
    assert splits["test"] == frozenset({"SUBJ_03"})
    assert get_split_patients("validation", required=True) == frozenset({"SUBJ_02"})


def test_load_valid_json_via_env(monkeypatch, tmp_path):
    json_path = tmp_path / "splits.json"
    json_path.write_text(
        json.dumps({"train": ["SUBJ_A"], "val": ["SUBJ_B"], "test": ["SUBJ_C"]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("MEDRESTORE_PATIENT_SPLITS", str(json_path))
    splits = load_local_patient_splits(required=True)
    assert splits["train"] == frozenset({"SUBJ_A"})
    assert splits["val"] == frozenset({"SUBJ_B"})
    assert splits["test"] == frozenset({"SUBJ_C"})
