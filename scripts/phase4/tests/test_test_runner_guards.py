"""Synthetic guard tests for the proposed Phase 4.11.2 test runners."""

import hashlib
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.test_guards import (
    TestAccessError,
    TestAccessGrant,
)
from scripts.phase4.evaluation.test_runner import (
    ArmSpec,
    SegCheckpointSpec,
    run_restoration_test,
    run_segmentation_test,
)

FAKE = ("FAKE01", "FAKE02", "FAKE03", "FAKE04", "FAKE05")


def _grant(patients=FAKE):
    return TestAccessGrant(
        authorization_id="AUTH-SYNTHETIC",
        protocol_sha256="a" * 64,
        dataset_manifest_sha256="b" * 64,
        patient_ids=frozenset(patients),
        expires_utc=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        token_sha256="0" * 64,
    )


def _fake_checkpoint(tmp_path, name="fake.pt"):
    p = tmp_path / name
    p.write_bytes(b"synthetic checkpoint bytes")
    return str(p), hashlib.sha256(p.read_bytes()).hexdigest()


def _image():
    torch.manual_seed(0)
    return torch.rand(1, 512, 512) * 2.0 - 1.0


def _restoration_dataset():
    return [{
        "sample_id": "S1",
        "patient_id": "FAKE01",
        "slice_index": 10,
        "dose_condition": "sim_dose_10pct",
        "image": _image(),
        "reference": _image(),
        "dose_fraction": torch.tensor(0.10),
    }]


def test_restoration_runner_writes_separate_outputs(tmp_path):
    ckpt, sha = _fake_checkpoint(tmp_path)
    arm = ArmSpec("fake_arm", ckpt, sha, lambda image, dose: image.clone())
    out = tmp_path / "restoration"
    summary = run_restoration_test(
        _restoration_dataset(), [arm], str(out), _grant(),
        "a" * 64, "b" * 64,
        manifest_rows=[{"patient_id": p, "slice_index": 10,
                        "dose_condition": "sim_dose_10pct", "split": "test"}
                       for p in FAKE],
        allowed_patients=FAKE,
    )
    assert summary["valid"] == 1 and summary["failed"] == 0
    assert (out / "restoration_per_sample.csv").is_file()
    assert (out / "restoration_summary.json").is_file()


def test_restoration_runner_rejects_unexpected_patient(tmp_path):
    ckpt, sha = _fake_checkpoint(tmp_path)
    arm = ArmSpec("fake_arm", ckpt, sha, lambda image, dose: image.clone())
    dataset = _restoration_dataset()
    dataset[0]["patient_id"] = "NOT-IN-GRANT"
    with pytest.raises(TestAccessError):
        run_restoration_test(
            dataset, [arm], str(tmp_path / "restoration"), _grant(),
            "a" * 64, "b" * 64, allowed_patients=FAKE,
        )


def test_restoration_runner_reports_failure_without_silent_omission(tmp_path):
    ckpt, sha = _fake_checkpoint(tmp_path)

    def boom(image, dose):
        raise RuntimeError("synthetic restore failure")

    arm = ArmSpec("boom_arm", ckpt, sha, boom)
    out = tmp_path / "restoration"
    with pytest.raises(TestAccessError):
        run_restoration_test(
            _restoration_dataset(), [arm], str(out), _grant(),
            "a" * 64, "b" * 64, allowed_patients=FAKE,
        )
    assert (out / "restoration_failures.csv").is_file()


def test_segmentation_runner_writes_patient_and_condition_tables(tmp_path):
    ckpt, sha = _fake_checkpoint(tmp_path, "seg.pt")
    label = torch.zeros(512, 512, dtype=torch.int64)
    label[:64, :] = 3
    spec = SegCheckpointSpec("fake_condition", 11, ckpt, sha,
                              lambda image: label.clone())
    out = tmp_path / "segmentation"
    summary = run_segmentation_test(
        [{
            "sample_id": "S1",
            "patient_id": "FAKE01",
            "slice_index": 10,
            "dose_condition": "sim_dose_10pct",
            "image": _image(),
            "label": label,
        }],
        [spec], str(out), _grant(), "a" * 64, "b" * 64,
        manifest_rows=[{"patient_id": p, "slice_index": 10,
                        "dose_condition": "sim_dose_10pct", "split": "test"}
                       for p in FAKE],
        allowed_patients=FAKE,
    )
    assert summary["valid"] == 1 and summary["failed"] == 0
    assert (out / "segmentation_per_patient.csv").is_file()
    assert (out / "segmentation_by_condition_seed.csv").is_file()
