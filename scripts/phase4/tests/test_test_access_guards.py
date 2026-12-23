"""Synthetic tests for Phase 4.11.2 test-access guards (no real patient data)."""

import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pytest
import torch

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.test_guards import (
    TestAccessError,
    assert_tensor_contract,
    load_test_grant,
    require_grant_matches,
    verify_file_sha256,
    verify_patient_rows,
)

FAKE_PATIENTS = ("FAKE01", "FAKE02", "FAKE03", "FAKE04", "FAKE05")


def _rows(patients=FAKE_PATIENTS, split="test"):
    return [{"patient_id": p, "split": split} for p in patients]


def test_whitelist_accepts_exact_fake_set():
    seen = verify_patient_rows(_rows(), "test", FAKE_PATIENTS, ("TRAIN01", "VAL01"))
    assert seen == frozenset(FAKE_PATIENTS)


def test_split_mismatch_rejected():
    with pytest.raises(TestAccessError):
        verify_patient_rows(_rows(split="val"), "test", FAKE_PATIENTS, ())


def test_forbidden_patient_rejected():
    rows = _rows() + [{"patient_id": "VAL01", "split": "test"}]
    with pytest.raises(TestAccessError):
        verify_patient_rows(rows, "test", FAKE_PATIENTS + ("VAL01",), ("VAL01",))


def test_outside_whitelist_rejected():
    rows = _rows() + [{"patient_id": "OTHER", "split": "test"}]
    with pytest.raises(TestAccessError):
        verify_patient_rows(rows, "test", FAKE_PATIENTS, ())


def test_missing_patient_rejected_when_exact():
    with pytest.raises(TestAccessError):
        verify_patient_rows(_rows(FAKE_PATIENTS[:4]), "test", FAKE_PATIENTS, ())


def test_sha256_verification(tmp_path):
    p = tmp_path / "fake_checkpoint.bin"
    p.write_bytes(b"not a real checkpoint")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert verify_file_sha256(str(p), digest) == digest
    with pytest.raises(TestAccessError):
        verify_file_sha256(str(p), "0" * 64)


def test_tensor_contract_accepts_valid_and_rejects_invalid():
    good = torch.zeros(1, 512, 512)
    assert_tensor_contract(good, shape=(1, 512, 512), name="good")

    with pytest.raises(TestAccessError):
        assert_tensor_contract(torch.zeros(1, 8, 8), shape=(1, 512, 512), name="bad_shape")
    with pytest.raises(TestAccessError):
        assert_tensor_contract(torch.zeros(1, 512, 512, dtype=torch.float64), name="bad_dtype")
    with pytest.raises(TestAccessError):
        assert_tensor_contract(torch.full((1, 512, 512), 2.0), name="bad_range")
    bad = torch.zeros(1, 512, 512)
    bad[0, 0, 0] = float("inf")
    with pytest.raises(TestAccessError):
        assert_tensor_contract(bad, name="nonfinite")


def _write_grant(tmp_path, token="secret-token", patients=FAKE_PATIENTS,
                 expires=None, protocol="a" * 64, manifest="b" * 64):
    grant = {
        "authorization_id": "AUTH-TEST-001",
        "protocol_sha256": protocol,
        "dataset_manifest_sha256": manifest,
        "patient_ids": list(patients),
        "expires_utc": (expires or (datetime.now(timezone.utc) + timedelta(hours=1))).isoformat(),
        "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
    }
    path = tmp_path / "grant.json"
    path.write_text(json.dumps(grant), encoding="utf-8")
    return str(path), grant


def test_grant_requires_token_and_matches_hashes(tmp_path):
    path, grant = _write_grant(tmp_path)
    loaded = load_test_grant(path, expected_patients=FAKE_PATIENTS,
                             env_token="secret-token")
    require_grant_matches(loaded, grant["protocol_sha256"],
                          grant["dataset_manifest_sha256"])
    assert loaded.patient_ids == frozenset(FAKE_PATIENTS)


def test_grant_rejects_missing_or_wrong_token(tmp_path):
    path, _ = _write_grant(tmp_path)
    with pytest.raises(TestAccessError):
        load_test_grant(path, expected_patients=FAKE_PATIENTS, env_token="")
    with pytest.raises(TestAccessError):
        load_test_grant(path, expected_patients=FAKE_PATIENTS, env_token="wrong")


def test_grant_rejects_expiry_and_patient_mismatch(tmp_path):
    past = datetime.now(timezone.utc) - timedelta(minutes=1)
    path, _ = _write_grant(tmp_path, expires=past)
    with pytest.raises(TestAccessError):
        load_test_grant(path, expected_patients=FAKE_PATIENTS, env_token="secret-token")

    path2, _ = _write_grant(tmp_path, patients=FAKE_PATIENTS[:4])
    with pytest.raises(TestAccessError):
        load_test_grant(path2, expected_patients=FAKE_PATIENTS, env_token="secret-token")


def test_grant_hash_mismatch_rejected(tmp_path):
    path, _ = _write_grant(tmp_path)
    loaded = load_test_grant(path, expected_patients=FAKE_PATIENTS,
                             env_token="secret-token")
    with pytest.raises(TestAccessError):
        require_grant_matches(loaded, "c" * 64, "b" * 64)
