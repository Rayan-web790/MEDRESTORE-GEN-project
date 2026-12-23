"""Isolated tests for the Phase 4.8.9 downstream executor.

Every test here runs on tiny in-memory fixtures inside pytest's tmp_path.
No real MedRestore training or validation sample is loaded, no generator
checkpoint is touched, and no experimental training run is performed. The
optimizer updates exercised below are TEST FIXTURES on a 4-parameter toy
model; they are not experimental results and must never be reported as such.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.training import train_downstream_segmentation as tds  # noqa: E402


# ---------------------------------------------------------------------------
# TINY FIXTURES (test-only; not part of the experiment)
# ---------------------------------------------------------------------------
class TinySegModel(nn.Module):
    """1x1-convolution toy segmenter: a stand-in for the 1,733,732-param U-Net."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.conv = nn.Conv2d(1, num_classes, kernel_size=1)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.bias


class TinyTrainDataset(Dataset):
    """8 synthetic 16x16 samples: indices 0-3 'real', 4-7 'augmented'."""

    def __init__(self, size: int = 16, count: int = 8):
        self.size = size
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict:
        generator = torch.Generator().manual_seed(int(index))
        image = torch.randn(1, self.size, self.size, generator=generator)
        labels = torch.randint(0, 4, (self.size, self.size), generator=generator)
        return {
            "sample_id": "toy_%02d" % index,
            "patient_id": "P%d" % ((index % 2) + 1),
            "image": image,
            "label": labels.long(),
            "label_np": labels.numpy(),
        }


class TinyValDataset(Dataset):
    """4 validation samples across 2 patient clusters."""

    def __init__(self, size: int = 16, count: int = 4):
        self.size = size
        self.count = count
        self.patient_ids = ["P1", "P1", "P2", "P2"]

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict:
        generator = torch.Generator().manual_seed(1000 + int(index))
        image = torch.randn(1, self.size, self.size, generator=generator)
        labels = torch.randint(1, 4, (self.size, self.size), generator=generator)
        return {
            "sample_id": "val_%02d" % index,
            "patient_id": self.patient_ids[index % len(self.patient_ids)],
            "image": image,
            "label": labels.long(),
        }


class TestPatientDataset(Dataset):
    """Loads a held-out test patient; every consumer must refuse it."""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict:
        return {
            "sample_id": "leak_00",
            "patient_id": sorted(tds.TEST_PATIENTS)[0],
            "image": torch.zeros(1, 8, 8),
            "label": torch.zeros(8, 8, dtype=torch.long),
        }


class FakeBaseDataset:
    """Minimal stand-in for MultiDoseCTDataset with a records table."""

    def __init__(self, size: int = 16, patients=("P1", "P2")):
        rows = []
        for index in range(4):
            rows.append({
                "sample_id": "P%d_sl%03d_dose10" % ((index % 2) + 1, index),
                "patient_id": patients[index % len(patients)],
            })
        self.records = pd.DataFrame(rows)
        self.size = size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        row = self.records.iloc[index]
        generator = torch.Generator().manual_seed(int(index))
        return {
            "sample_id": row["sample_id"],
            "patient_id": row["patient_id"],
            "label_np": None,
            "full": torch.randn(1, self.size, self.size, generator=generator),
            "noisy": torch.randn(1, self.size, self.size, generator=generator),
        }


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def tiny_plan(condition: str = "real_only", target_real: int = 4,
              target_aug: int = 4) -> dict:
    return {
        "condition": condition,
        "condition_id": "COND_TEST",
        "target_real": target_real,
        "target_aug": target_aug,
        "pool_kind": "real",
        "synthetic_subset_rule_id": None,
        "pool_note": "tiny fixture",
    }


def tiny_protocol_config() -> dict:
    return {"loss_function": "Combined Dice + Cross-Entropy (equal weighting)"}


def run_tiny(tmp_path, *, total_steps: int = 4, batch_size: int = 2,
             schedule=None, resume_from=None, plan=None, val_every: int = 2,
             validator=None, dataset=None, model=None):
    """Drive the real training loop on toy data. TEST FIXTURE, not an experiment."""
    condition, seed = "real_only", 42
    namespace = tds.run_namespace(condition, seed)
    log_dir = str(tmp_path / namespace)
    ckpt_dir = str(tmp_path / "ckpt" / namespace)
    log_root = str(tmp_path)
    ckpt_root = str(tmp_path / "ckpt")

    total_presentations = total_steps * batch_size
    default_real = total_presentations // 2
    plan = plan or tiny_plan(target_real=default_real,
                             target_aug=total_presentations - default_real)
    dataset = dataset or TinyTrainDataset()
    if schedule is None:
        schedule = tds.build_exact_schedule(
            4, 4, plan["target_real"], plan["target_aug"], seed,
            total_presentations)

    model = model or TinySegModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    criterion = tds.CombinedDiceCELoss()

    original_validate = tds.validate_downstream
    if validator is not None:
        tds.validate_downstream = validator
    try:
        manifest = tds.train_run(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_dataset=dataset,
            val_dataset=TinyValDataset(),
            condition=condition,
            seed=seed,
            plan=plan,
            protocol_config=tiny_protocol_config(),
            protocol_sha256="0" * 64,
            schedule=schedule,
            n_real_pool=4,
            val_patient_whitelist={"P1", "P2"},
            log_dir=log_root,
            ckpt_dir=ckpt_root,
            total_steps=total_steps,
            batch_size=batch_size,
            val_every=val_every,
            log_every=1,
            num_workers=0,
            resume_from=resume_from,
            expected_val_samples=len(TinyValDataset()),
            expected_val_patients=2,
            bootstrap_replicates=20,
            bootstrap_level=0.95,
            run_metadata={"input_hashes": {"protocol": "abc"}},
            log_fn=lambda *_: None,
        )
    finally:
        tds.validate_downstream = original_validate

    return manifest, log_dir, ckpt_dir


def validation_stub(values):
    """Return a validator that reports pre-scripted mean_dice_macro values."""
    calls = {"n": 0}

    def _validate(**kwargs):
        index = min(calls["n"], len(values) - 1)
        calls["n"] += 1
        score = float(values[index])
        metrics = {key: score for key in tds.PROTOCOL_METRIC_ORDER}
        return tds.ValidationResult(
            step=int(kwargs["step"]),
            n_samples=len(TinyValDataset()),
            n_patients=2,
            metrics=metrics,
            per_patient={"P1": dict(metrics), "P2": dict(metrics)},
            patient_mean=dict(metrics),
            patient_std={key: 0.0 for key in metrics},
            bootstrap_ci={key: (score, score) for key in metrics},
            val_loss=1.0,
        )

    _validate.calls = calls
    return _validate


# ---------------------------------------------------------------------------
# 1. TRAINING-LOOP WIRING
# ---------------------------------------------------------------------------
def test_training_loop_applies_optimizer_updates(tmp_path):
    model = TinySegModel()
    before = tds.param_signature(model)
    manifest, log_dir, ckpt_dir = run_tiny(tmp_path, model=model)

    assert manifest["status"] == "COMPLETE"
    assert abs(tds.param_signature(model) - before) > 0.0
    assert manifest["checks"]["model_weights_changed"] is True
    assert manifest["checks"]["optimizer_updates_applied"] is True
    assert all(manifest["checks"].values())
    assert os.path.isfile(os.path.join(log_dir, "RUN_SUCCESS.json"))


def test_optimizer_step_and_presentation_counting(tmp_path):
    manifest, _, _ = run_tiny(tmp_path, total_steps=5, batch_size=3,
                              val_every=5,
                              plan=tiny_plan(target_real=8, target_aug=7))
    assert manifest["total_optimizer_steps"] == 5
    assert manifest["total_presentations"] == 15
    assert manifest["actual_real_presentations"] == 8
    assert manifest["actual_augmented_presentations"] == 7
    assert manifest["checks"]["presentations_completed"] is True


def test_short_schedule_is_rejected(tmp_path):
    with pytest.raises(tds.TrainingError, match="requires"):
        run_tiny(tmp_path, total_steps=4, batch_size=2, schedule=[0, 1, 2, 3, 4, 5])


def test_failure_mid_run_leaves_no_success_marker(tmp_path):
    class ExplodingCriterion(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, logits, targets):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("simulated failure at step 3")
            return nn.functional.cross_entropy(logits, targets)

    condition, seed = "real_only", 42
    namespace = tds.run_namespace(condition, seed)
    log_dir = str(tmp_path / namespace)
    ckpt_dir = str(tmp_path / "ckpt" / namespace)
    schedule = tds.build_exact_schedule(4, 4, 4, 4, seed, 8)

    with pytest.raises(RuntimeError, match="simulated failure"):
        tds.train_run(
            model=TinySegModel(),
            optimizer=torch.optim.AdamW(TinySegModel().parameters(), lr=1e-3),
            criterion=ExplodingCriterion(),
            train_dataset=TinyTrainDataset(),
            val_dataset=TinyValDataset(),
            condition=condition, seed=seed, plan=tiny_plan(),
            protocol_config=tiny_protocol_config(),
            protocol_sha256="0" * 64, schedule=schedule, n_real_pool=4,
            val_patient_whitelist={"P1", "P2"},
            log_dir=str(tmp_path), ckpt_dir=str(tmp_path / "ckpt"),
            total_steps=4, batch_size=2,
            val_every=2, log_every=1, expected_val_samples=4,
            expected_val_patients=2, bootstrap_replicates=10,
            log_fn=lambda *_: None,
        )
    assert not os.path.isfile(os.path.join(log_dir, "RUN_SUCCESS.json"))


# ---------------------------------------------------------------------------
# 2. VALIDATION AND CHECKPOINT SELECTION
# ---------------------------------------------------------------------------
def test_best_checkpoint_follows_selection_metric(tmp_path):
    # Validation at steps 2 and 4; the second pass is worse, so step 2 must win.
    stub = validation_stub([0.80, 0.55])
    manifest, _, ckpt_dir = run_tiny(tmp_path, total_steps=4, batch_size=2,
                                     val_every=2, validator=stub)

    assert manifest["best"]["step"] == 2
    assert manifest["best"]["selection_value"] == pytest.approx(0.80)
    assert manifest["final"]["step"] == 4
    assert manifest["validation"]["passes"] == 2
    assert manifest["validation"]["selection_metric"] == tds.CHECKPOINT_SELECTION_METRIC

    best = tds.load_checkpoint(os.path.join(ckpt_dir, "best_checkpoint.pt"))
    assert best["optimizer_step"] == 2
    assert best["selection_metric"] == tds.CHECKPOINT_SELECTION_METRIC
    assert best["selection_value"] == pytest.approx(0.80)


def test_selection_metric_is_declared_protocol_metric():
    assert tds.CHECKPOINT_SELECTION_METRIC == tds.PROTOCOL_METRIC_ORDER[0]
    assert tds.IMPLEMENTATION_DEFAULTS["checkpoint_selection_direction"] == "maximize"

    protocol = tds.load_protocol()
    selection = protocol["downstream_augmentation_matrix"]["checkpoint_selection"]
    assert selection["metric"] == tds.CHECKPOINT_SELECTION_METRIC
    assert selection["direction"] == "maximize"
    assert selection["scope"] == "per_run"
    assert selection["tie_break"]["rule"] == "earliest_step_wins"
    assert selection["evaluation_data"].startswith("REAL_VALIDATION_IMAGES_ONLY")

    # The executor refuses a protocol that disagrees with the selection contract.
    amended = json.loads(json.dumps(protocol))
    amended["downstream_augmentation_matrix"]["checkpoint_selection"]["direction"] = "minimize"
    with pytest.raises(tds.ProtocolError, match="checkpoint_selection.direction"):
        tds.resolve_downstream_config(amended)

    wrong_version = json.loads(json.dumps(protocol))
    wrong_version["protocol_version"] = "1.4.0-amended"
    with pytest.raises(tds.ProtocolError, match="Protocol version"):
        tds.resolve_downstream_config(wrong_version)


def test_tie_break_keeps_the_earliest_step(tmp_path):
    # Two equal scores: strict improvement only, so step 2 must be retained.
    stub = validation_stub([0.61, 0.61])
    manifest, _, _ = run_tiny(tmp_path, total_steps=4, batch_size=2,
                              val_every=2, validator=stub)
    assert manifest["best"]["step"] == 2
    assert manifest["best"]["selection_value"] == pytest.approx(0.61)


def test_non_finite_validation_metric_is_a_hard_failure():
    model = TinySegModel()
    loader = DataLoader(TinyValDataset(), batch_size=2, shuffle=False)
    original = tds.metrics_from_confusion

    def poisoned(cm, num_classes):
        metrics = original(cm, num_classes)
        metrics[tds.CHECKPOINT_SELECTION_METRIC] = float("nan")
        return metrics

    tds.metrics_from_confusion = poisoned
    try:
        with pytest.raises(tds.TrainingError, match="non-finite"):
            tds.validate_downstream(model=model, loader=loader,
                                    device=torch.device("cpu"), step=2,
                                    patient_whitelist={"P1", "P2"},
                                    bootstrap_replicates=5)
    finally:
        tds.metrics_from_confusion = original


def test_missing_validation_metric_is_a_hard_failure():
    model = TinySegModel()
    loader = DataLoader(TinyValDataset(), batch_size=2, shuffle=False)
    original = tds.metrics_from_confusion

    def incomplete(cm, num_classes):
        metrics = original(cm, num_classes)
        metrics.pop("mean_iou_macro")
        return metrics

    tds.metrics_from_confusion = incomplete
    try:
        with pytest.raises(tds.TrainingError, match="missing protocol metrics"):
            tds.validate_downstream(model=model, loader=loader,
                                    device=torch.device("cpu"), step=2,
                                    patient_whitelist={"P1", "P2"},
                                    bootstrap_replicates=5)
    finally:
        tds.metrics_from_confusion = original


# ---------------------------------------------------------------------------
# 11. CROSS-SEED AGGREGATION GATING
# ---------------------------------------------------------------------------
def write_fake_seed(log_root, condition, seed, value, protocol_sha256="a" * 64,
                    marker=True, checks=None):
    """Write a completed-run fixture in the real on-disk layout."""
    run_dir = os.path.join(str(log_root), tds.run_namespace(condition, seed))
    os.makedirs(run_dir, exist_ok=True)
    metrics = {key: float(value) for key in tds.PROTOCOL_METRIC_ORDER}
    with open(os.path.join(run_dir, "best_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "namespace": tds.run_namespace(condition, seed),
            "condition": condition,
            "condition_id": tds.CONDITION_POOL_SPEC[condition]["cond_id"],
            "seed": int(seed),
            "selection_metric": tds.CHECKPOINT_SELECTION_METRIC,
            "best_step": 500,
            "best_value": float(value),
            "best_metrics": metrics,
            "best_patient_mean": metrics,
            "best_patient_std": {key: 0.0 for key in metrics},
            "best_bootstrap_ci": {key: [0.0, 1.0] for key in metrics},
            "final_metrics": metrics,
            "validation_passes": 10,
            "protocol_sha256": protocol_sha256,
        }, handle)
    if marker:
        with open(os.path.join(run_dir, "RUN_SUCCESS.json"), "w", encoding="utf-8") as handle:
            json.dump({
                "status": "COMPLETE",
                "namespace": tds.run_namespace(condition, seed),
                "condition": condition,
                "condition_id": tds.CONDITION_POOL_SPEC[condition]["cond_id"],
                "seed": int(seed),
                "protocol_sha256": protocol_sha256,
                "checks": checks if checks is not None else {"all": True},
            }, handle)
    return run_dir


def test_aggregate_is_three_seed_mean_and_std(tmp_path):
    for seed, value in zip(tds.PROTOCOL_SEEDS, (0.30, 0.31, 0.32)):
        write_fake_seed(tmp_path, "real_only", seed, value)

    summary = tds.aggregate_seeds("real_only", str(tmp_path))
    row = [r for r in summary["metrics"]
           if r["metric"] == tds.CHECKPOINT_SELECTION_METRIC][0]
    assert summary["complete"] is True
    assert summary["protocol_sha256"] == "a" * 64
    assert row["n_seeds"] == 3
    assert row["mean"] == pytest.approx(0.31)
    assert row["std"] == pytest.approx(0.01)
    assert os.path.isfile(os.path.join(str(tmp_path), "real_only",
                                       "aggregate_seed_summary.csv"))


def test_aggregate_never_includes_incomplete_or_markerless_runs(tmp_path):
    write_fake_seed(tmp_path, "real_only", 42, 0.30)
    # 43 has metrics but no RUN_SUCCESS.json; 44 has nothing at all.
    write_fake_seed(tmp_path, "real_only", 43, 0.90, marker=False)

    summary = tds.aggregate_seeds("real_only", str(tmp_path))
    assert summary["complete"] is False
    assert summary["seeds_present"] == [42]
    assert len(summary["seeds_missing"]) == 2
    row = [r for r in summary["metrics"]
           if r["metric"] == tds.CHECKPOINT_SELECTION_METRIC][0]
    assert row["n_seeds"] == 1
    assert row["mean"] == pytest.approx(0.30)  # the 0.90 fixture is excluded


def test_aggregate_refuses_a_marker_with_failed_checks(tmp_path):
    write_fake_seed(tmp_path, "real_only", 42, 0.30,
                    checks={"presentations_completed": False})
    with pytest.raises(tds.TrainingError, match="failed checks"):
        tds.aggregate_seeds("real_only", str(tmp_path))


def test_aggregate_refuses_mixed_protocol_hashes(tmp_path):
    write_fake_seed(tmp_path, "real_only", 42, 0.30, protocol_sha256="a" * 64)
    write_fake_seed(tmp_path, "real_only", 43, 0.31, protocol_sha256="b" * 64)
    with pytest.raises(tds.TrainingError, match="different protocols"):
        tds.aggregate_seeds("real_only", str(tmp_path))


def test_aggregate_refuses_foreign_namespace(tmp_path):
    run_dir = write_fake_seed(tmp_path, "real_only", 42, 0.30)
    path = os.path.join(run_dir, "best_metrics.json")
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["namespace"] = tds.run_namespace("real_classical", 42)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    with pytest.raises(tds.TrainingError, match="does not belong to"):
        tds.aggregate_seeds("real_only", str(tmp_path))


def test_validation_cohort_size_is_enforced(tmp_path):
    stub = validation_stub([0.5, 0.5])
    original = stub

    def wrong_cohort(**kwargs):
        result = original(**kwargs)
        result.n_samples = 99
        return result

    with pytest.raises(tds.TrainingError, match="frozen cohort"):
        run_tiny(tmp_path, total_steps=2, batch_size=2, val_every=2,
                 validator=wrong_cohort)


# ---------------------------------------------------------------------------
# 3. CHECKPOINT SERIALIZATION
# ---------------------------------------------------------------------------
def test_checkpoint_roundtrip_preserves_weights(tmp_path):
    model = TinySegModel()
    manifest, _, ckpt_dir = run_tiny(tmp_path, model=model)

    final_path = os.path.join(ckpt_dir, "final_checkpoint.pt")
    payload = tds.load_checkpoint(final_path)
    clone = TinySegModel()
    clone.load_state_dict(payload["model_state_dict"])

    probe = torch.randn(1, 1, 16, 16)
    with torch.no_grad():
        assert torch.allclose(model(probe), clone(probe), atol=1e-6)

    assert payload["optimizer_step"] == manifest["total_optimizer_steps"]
    assert payload["protocol_sha256"] == "0" * 64
    assert payload["condition"] == "real_only"
    assert payload["seed"] == 42
    assert "optimizer_state_dict" in payload


def test_checkpoint_rejects_wrong_step(tmp_path):
    _, _, ckpt_dir = run_tiny(tmp_path, total_steps=2, batch_size=2, val_every=2)
    path = os.path.join(ckpt_dir, "final_checkpoint.pt")
    with pytest.raises(tds.TrainingError, match="records step"):
        tds.verify_checkpoint_roundtrip(path, TinySegModel(), expected_step=99)


# ---------------------------------------------------------------------------
# 4. LOGS AND REPRODUCIBILITY METADATA
# ---------------------------------------------------------------------------
def test_logs_and_manifest_metadata(tmp_path):
    manifest, log_dir, _ = run_tiny(tmp_path, total_steps=4, batch_size=2)

    train_log = pd.read_csv(os.path.join(log_dir, "train_log.csv"))
    val_log = pd.read_csv(os.path.join(log_dir, "val_log.csv"))
    assert list(train_log["optimizer_step"]) == [1, 2, 3, 4]
    assert list(val_log["optimizer_step"]) == [2, 4]
    assert "mean_dice_macro" in val_log.columns
    assert "patient_mean_dice_macro" in val_log.columns

    for name in ("run_manifest.json", "best_metrics.json"):
        with open(os.path.join(log_dir, name), encoding="utf-8") as handle:
            json.load(handle)

    assert manifest["protocol_sha256"] == "0" * 64
    assert manifest["seed"] == 42
    assert manifest["batch_size"] == 2
    assert manifest["optimizer"]["name"].lower() == "adamw"
    assert manifest["output_namespace"] if "output_namespace" in manifest else True
    assert manifest["input_hashes"] == {"protocol": "abc"}
    assert manifest["seeds"] == {"python": 42, "numpy": 42, "torch": 42,
                                 "dataloader_generator": 42}
    assert manifest["schedule_sha256"] == tds.schedule_fingerprint(
        tds.build_exact_schedule(4, 4, 4, 4, 42, 8))


def test_reproducibility_metadata_contains_required_fields(tmp_path):
    state = {
        "protocol_sha256": "f" * 64,
        "config": {
            "protocol_version": "test",
            "optimizer_steps_per_run": 5000,
            "batch_size": 8,
            "total_presentations": 40000,
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "loss_function": "Combined Dice + Cross-Entropy",
            "evaluation_target": "REAL_VALIDATION_IMAGES_ONLY",
            "results_reporting": "Mean +/- std over 3 seeds",
            "statistical": {},
        },
        "plan": {
            "condition": "real_only", "condition_id": "COND_1",
            "target_real": 40000, "target_aug": 0,
            "synthetic_pool_size": None, "synthetic_subset_rule_id": None,
        },
        "paths": {"namespace": "real_only_seed42"},
        "built": {"n_real_pool": 780, "n_aug_pool": 0, "dataset": range(780),
                  "note": "real 780 + 0"},
        "input_hashes": {"protocol": "abc", "patient_split": "def"},
    }
    model = TinySegModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    meta = tds.reproducibility_metadata(state, 42, torch.device("cpu"),
                                        optimizer, model)

    for key in ("protocol_sha256", "condition", "seed", "model_config",
                "model_architecture", "input_hashes", "optimizer_state",
                "implementation_defaults", "presentation_targets"):
        assert key in meta, key
    assert meta["seed"] == 42
    assert meta["input_hashes"]["patient_split"] == "def"
    assert meta["model_architecture"] == "DownstreamSegmentationUNet"


# ---------------------------------------------------------------------------
# 5. RESUME
# ---------------------------------------------------------------------------
def test_resume_continues_from_recorded_step(tmp_path):
    manifest, _, ckpt_dir = run_tiny(tmp_path, total_steps=4, batch_size=2,
                                     val_every=2)
    latest = os.path.join(ckpt_dir, "latest_checkpoint.pt")
    payload = tds.load_checkpoint(latest)
    assert payload["optimizer_step"] == 4

    model = TinySegModel()
    model.load_state_dict(payload["model_state_dict"])
    resumed, log_dir, _ = run_tiny(
        tmp_path, total_steps=6, batch_size=2, val_every=2,
        schedule=tds.build_exact_schedule(4, 4, 4, 8, 42, 12),
        plan=tiny_plan(target_real=4, target_aug=8),
        resume_from=latest, model=model)

    assert resumed["total_optimizer_steps"] == 6
    assert resumed["checks"]["optimizer_updates_applied"] is True
    assert os.path.isfile(os.path.join(log_dir, "RUN_SUCCESS.json"))


def test_resume_rejects_foreign_checkpoint(tmp_path):
    _, _, ckpt_dir = run_tiny(tmp_path, total_steps=2, batch_size=2, val_every=2)
    latest = os.path.join(ckpt_dir, "latest_checkpoint.pt")
    payload = tds.load_checkpoint(latest)
    payload["seed"] = 43
    torch.save(payload, latest + ".foreign.pt")

    with pytest.raises(tds.TrainingError, match="belongs to"):
        run_tiny(tmp_path, total_steps=2, batch_size=2, val_every=2,
                 resume_from=latest + ".foreign.pt")


# ---------------------------------------------------------------------------
# 6. DATASET / INPUT FAILURE BEHAVIOUR
# ---------------------------------------------------------------------------
def test_missing_synthetic_file_raises_and_never_falls_back(tmp_path):
    synth_dir = tmp_path / "empty_synth"
    synth_dir.mkdir()
    dataset = tds.SyntheticDownstreamDataset(
        str(synth_dir), FakeBaseDataset(), condition_id="synth_0.5x_lambda_0.05")

    assert len(dataset.missing_files()) == len(dataset)
    with pytest.raises(FileNotFoundError, match="Missing synthetic file"):
        dataset[0]

    with pytest.raises(tds.TrainingError, match="missing"):
        tds.preflight_synthetic_files(
            {"condition": "synth_0.5x_lambda_0.05", "pool_kind": "synthetic"},
            {"augmented_dataset": dataset})


def test_missing_synthetic_directory_is_rejected_constructing_the_condition():
    with pytest.raises(tds.TrainingError, match="synthetic directory"):
        tds.build_train_dataset(
            "synth_0.5x_lambda_0.05",
            {"condition": "synth_0.5x_lambda_0.05",
             "pool_kind": "synthetic",
             "generator_checkpoint": "x/model_c_lambda_0.05/generator.pt",
             "expected_real_pool": 4, "expected_aug_pool": 2,
             "expected_total_pool": 6},
            FakeBaseDataset(), synthetic_dirs={})


def test_malformed_synthetic_payload_raises(tmp_path):
    base = FakeBaseDataset()
    synth_dir = tmp_path / "synth"
    synth_dir.mkdir()
    sample_id = base[0]["sample_id"]
    torch.save({"something_else": torch.zeros(1, 16, 16)},
               str(synth_dir / ("%s.pt" % sample_id)))

    dataset = tds.SyntheticDownstreamDataset(str(synth_dir), base)
    with pytest.raises(tds.TrainingError, match="restored_normalized"):
        dataset[0]


def test_synthetic_bulk_pool_includes_every_base_identity(tmp_path):
    base = FakeBaseDataset()
    synth_dir = tmp_path / "synth"
    synth_dir.mkdir()
    for index in range(len(base)):
        sample_id = base[index]["sample_id"]
        torch.save({"restored_normalized": torch.zeros(1, 16, 16)},
                   str(synth_dir / ("%s.pt" % sample_id)))

    dataset = tds.SyntheticDownstreamDataset(str(synth_dir), base)
    assert len(dataset) == len(base)


def test_synthetic_geometry_mismatch_is_not_silently_resized(tmp_path):
    base = FakeBaseDataset()
    synth_dir = tmp_path / "synth"
    synth_dir.mkdir()
    sample_id = base[0]["sample_id"]
    torch.save({"restored_normalized": torch.zeros(1, 8, 8)},
               str(synth_dir / ("%s.pt" % sample_id)))

    dataset = tds.SyntheticDownstreamDataset(str(synth_dir), base)
    with pytest.raises(tds.TrainingError, match="will not resize"):
        dataset[0]


def test_half_resolution_subset_rule_selects_390_of_780():
    # Mirrors the frozen 780-sample / 39-patient training pool.
    rows = []
    for patient in range(39):
        for slice_index in range(10):
            for dose in ("10", "25"):
                rows.append({
                    "sample_id": "C%03d_sl%03d_dose%s"
                                 % (patient, slice_index * 3, dose),
                    "patient_id": "C%03d" % patient,
                })
    base = FakeBaseDataset()
    base.records = pd.DataFrame(rows)

    selected = tds.select_0_5x_synthetic_subset(base)
    assert len(selected) == 390
    assert len(set(selected)) == 390


# ---------------------------------------------------------------------------
# 7. TEST-PARTITION PROTECTION
# ---------------------------------------------------------------------------
def test_real_dataset_blocks_test_patient():
    with pytest.raises(tds.TestPartitionViolation, match="test patient"):
        tds.RealDownstreamDataset(TestPatientDataset())[0]


def test_validation_blocks_test_patient():
    loader = DataLoader(TestPatientDataset(), batch_size=1)
    with pytest.raises(tds.TestPartitionViolation):
        tds.validate_downstream(TinySegModel(), loader, torch.device("cpu"),
                                patient_whitelist={"P1", "P2"})


def test_validation_blocks_patients_outside_frozen_cohort():
    loader = DataLoader(TinyValDataset(), batch_size=2)
    with pytest.raises(tds.TestPartitionViolation, match="outside the frozen"):
        tds.validate_downstream(TinySegModel(), loader, torch.device("cpu"),
                                patient_whitelist={"<LOCAL_PATIENT_ID>"})


def test_assert_not_test_patient_is_a_hard_guard():
    for patient in tds.TEST_PATIENTS:
        with pytest.raises(tds.TestPartitionViolation):
            tds.assert_not_test_patient(patient, "unit-test")
    tds.assert_not_test_patient(sorted(tds.TRAIN_PATIENTS)[0], "unit-test")


# ---------------------------------------------------------------------------
# 8. NAMESPACES AND CONDITION CONFIGURATION
# ---------------------------------------------------------------------------
def test_eighteen_namespaces_are_unique_and_isolated():
    result = tds.assert_unique_namespaces()
    assert result["count"] == 18
    namespaces = result["namespaces"]
    assert len(set(namespaces)) == 18
    paths = [tds.run_paths(c, s) for c in tds.CONDITION_NAMES for s in tds.PROTOCOL_SEEDS]
    for key in ("log_dir", "ckpt_dir", "best_checkpoint", "final_checkpoint"):
        assert len({entry[key] for entry in paths}) == 18
    assert len({entry["namespace"] for entry in paths}) == 18


def test_namespace_validation_rejects_duplicates():
    with pytest.raises(tds.TrainingError, match="Duplicate"):
        tds.assert_unique_namespaces(["real_only_seed42"] * 18)


def test_all_six_conditions_resolve_protocol_budgets_and_sources():
    protocol = tds.load_protocol()
    config = tds.resolve_downstream_config(protocol)

    expected = {
        "real_only": (40000, 0, "real", 780, 0),
        "real_classical": (20000, 20000, "P1_NLM", 780, 780),
        "synth_0.5x_lambda_0.05": (26667, 13333, "synthetic", 780, 390),
        "synth_1.0x_lambda_0.05": (20000, 20000, "synthetic", 780, 780),
        "synth_0.5x_lambda_0.00": (26667, 13333, "synthetic", 780, 390),
        "synth_1.0x_lambda_0.00": (20000, 20000, "synthetic", 780, 780),
    }
    seen_checkpoints = set()
    for condition, (real, aug, kind, real_pool, aug_pool) in expected.items():
        plan = tds.resolve_condition_plan(config, condition)
        assert (plan["target_real"], plan["target_aug"]) == (real, aug)
        assert plan["pool_kind"] == kind
        assert (plan["expected_real_pool"], plan["expected_aug_pool"]) == (real_pool, aug_pool)
        assert plan["expected_real_pool"] + plan["expected_aug_pool"] == plan["expected_total_pool"]
        if kind == "synthetic":
            seen_checkpoints.add(plan["generator_checkpoint"])
            variant = tds.generator_variant_for(plan)
            assert variant.startswith("model_c_lambda_")
            assert plan["synthetic_pool_size"] == aug_pool
        else:
            assert plan["generator_checkpoint"] is None

    # COND_3/5 and COND_4/6 differ only by generator, never by pool size.
    assert len(seen_checkpoints) == 2
    assert tds.resolve_condition_plan(
        config, "synth_0.5x_lambda_0.05")["generator_checkpoint"] != \
        tds.resolve_condition_plan(config, "synth_0.5x_lambda_0.00")["generator_checkpoint"]


def test_unknown_condition_and_seed_are_rejected():
    protocol = tds.load_protocol()
    config = tds.resolve_downstream_config(protocol)
    with pytest.raises(tds.ProtocolError, match="Unknown condition"):
        tds.resolve_condition_plan(config, "not_a_condition")
    with pytest.raises(tds.TrainingError, match="frozen protocol seeds"):
        tds.prepare_run("real_only", 45)


# ---------------------------------------------------------------------------
# 9. BUDGET AND PROTOCOL CONSISTENCY HELPERS
# ---------------------------------------------------------------------------
def test_presentation_budget_derivation_matches_protocol():
    for condition, (real, aug) in tds.CONDITION_PRESENTATION_BUDGET.items():
        entry = {
            "real_only": (0.0, 0.0),
            "real_classical": (0.0, 1.0),
            "synth_0.5x_lambda_0.05": (0.5, 0.0),
            "synth_1.0x_lambda_0.05": (1.0, 0.0),
            "synth_0.5x_lambda_0.00": (0.5, 0.0),
            "synth_1.0x_lambda_0.00": (1.0, 0.0),
        }[condition]
        assert tds.derive_presentation_budget(40000, entry[0], entry[1]) == (real, aug)


def test_schedule_is_exact_and_deterministic():
    first = tds.build_exact_schedule(780, 390, 26667, 13333, 42)
    second = tds.build_exact_schedule(780, 390, 26667, 13333, 42)
    other = tds.build_exact_schedule(780, 390, 26667, 13333, 43)

    assert len(first) == 40000
    assert first == second
    assert first != other
    assert sum(1 for i in first if i < 780) == 26667
    assert sum(1 for i in first if i >= 780) == 13333


def test_combined_loss_is_finite_and_differentiable():
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    targets = torch.randint(0, 4, (2, 8, 8))
    loss = tds.CombinedDiceCELoss()(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_threshold_labels_are_four_class():
    hu = torch.tensor([[-950.0, -500.0, 0.0, 900.0]])
    norm = (2.0 * ((hu + 1000.0) / 2500.0)) - 1.0
    labels = tds.derive_compartment_labels(norm.unsqueeze(0))
    assert labels.tolist() == [[0, 1, 2, 3]]


# ---------------------------------------------------------------------------
# 10. CLI / EXIT-CODE CONTRACT (no real data touched)
# ---------------------------------------------------------------------------
def test_cli_refuses_real_training_without_authorization(monkeypatch, capsys):
    called = {"count": 0}

    def boom(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("run_single must not be reached without authorization")

    monkeypatch.setattr(tds, "run_single", boom)
    code = tds.main(["--condition", "real_only", "--seed", "42"])
    assert code == 2
    assert called["count"] == 0
    assert "authorize-training" in capsys.readouterr().out


def test_cli_list_reports_eighteen_runs(capsys):
    assert tds.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "18 runs" in out
    for condition in tds.CONDITION_NAMES:
        assert "%s_seed42" % condition in out


def test_cli_rejects_unregistered_seed():
    with pytest.raises(SystemExit):
        tds.main(["--condition", "real_only", "--seed", "45", "--dry_run"])


def test_cli_maps_execution_errors_to_exit_code_one(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise tds.TrainingError("synthetic file missing")

    monkeypatch.setattr(tds, "dry_run_checks", fail)
    assert tds.main(["--condition", "real_only", "--seed", "42", "--dry_run"]) == 1
    assert "synthetic file missing" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 12. COND_2 MIXED POOL: SAMPLE SCHEMA AND COLLATION
# ---------------------------------------------------------------------------
# COND_2 (real_classical) is the only condition whose training pool mixes two
# dataset classes: RealDownstreamDataset (indices [0, 780)) and
# NLMDenoisedDownstreamDataset (indices [780, 1560)). torch's default_collate
# derives a batch's key set from its FIRST element, so a key present on one
# sample type and absent from the other raises KeyError as soon as a batch
# begins with the type that has it. Every sample type must therefore carry one
# identical key set. These tests use toy fixtures only: no real sample, no
# generator checkpoint, no training and no optimizer update.
COND2_POOL_REAL = 780
COND2_PATCH = 32
COND2_SAMPLE_KEYS = {
    "sample_id", "patient_id", "image", "label",
    "is_augmented", "is_synthetic", "is_nlm_denoised",
}


def cond2_base(n: int = 4) -> FakeBaseDataset:
    """Toy base dataset; patient ids stay outside the frozen test partition."""
    base = FakeBaseDataset(size=COND2_PATCH)
    if n != len(base.records):
        base.records = pd.DataFrame([
            {"sample_id": "S%04d_sl000_dose10" % index,
             "patient_id": "C%03d" % (index % 39)}
            for index in range(n)])
    return base


def cond2_synthetic(tmp_path, base: FakeBaseDataset) -> tds.SyntheticDownstreamDataset:
    synth_dir = tmp_path / "synth_cond2_schema"
    synth_dir.mkdir()
    for index in range(len(base)):
        sample_id = base[index]["sample_id"]
        torch.save(
            {"restored_normalized": torch.zeros(1, COND2_PATCH, COND2_PATCH)},
            str(synth_dir / ("%s.pt" % sample_id)))
    return tds.SyntheticDownstreamDataset(
        str(synth_dir), base, patch_size=COND2_PATCH, seed=42)


def cond2_mixed_loader(dataset, indices):
    return DataLoader(dataset, batch_size=len(indices),
                      sampler=tds.IndexScheduleSampler(indices), num_workers=0)


def test_all_four_sample_types_share_one_dictionary_schema(tmp_path):
    base = cond2_base()
    real = tds.RealDownstreamDataset(base, patch_size=COND2_PATCH, seed=42)
    validation = tds.ValidationDownstreamDataset(base)
    synthetic = cond2_synthetic(tmp_path, base)
    nlm = tds.NLMDenoisedDownstreamDataset(base, patch_size=COND2_PATCH, seed=42)

    for name, sample in (("real", real[0]), ("validation", validation[0]),
                         ("synthetic", synthetic[0]), ("nlm", nlm[0])):
        assert set(sample) == COND2_SAMPLE_KEYS, name


def test_nlm_metadata_flag_is_true_only_for_nlm_samples(tmp_path):
    base = cond2_base()
    real = tds.RealDownstreamDataset(base, patch_size=COND2_PATCH, seed=42)
    validation = tds.ValidationDownstreamDataset(base)
    synthetic = cond2_synthetic(tmp_path, base)
    nlm = tds.NLMDenoisedDownstreamDataset(base, patch_size=COND2_PATCH, seed=42)

    assert real[0]["is_nlm_denoised"] is False
    assert validation[0]["is_nlm_denoised"] is False
    assert synthetic[0]["is_nlm_denoised"] is False
    assert nlm[0]["is_nlm_denoised"] is True


def test_real_only_and_nlm_only_batches_collate(tmp_path):
    base = cond2_base()
    real = tds.RealDownstreamDataset(base, patch_size=COND2_PATCH, seed=42)
    nlm = tds.NLMDenoisedDownstreamDataset(base, patch_size=COND2_PATCH, seed=42)

    real_batch = next(iter(cond2_mixed_loader(real, [0, 1])))
    assert real_batch["image"].shape == (2, 1, COND2_PATCH, COND2_PATCH)
    assert real_batch["label"].shape == (2, COND2_PATCH, COND2_PATCH)
    assert real_batch["label"].dtype == torch.long
    assert real_batch["is_nlm_denoised"].tolist() == [False, False]

    nlm_batch = next(iter(cond2_mixed_loader(nlm, [2, 3])))
    assert nlm_batch["image"].shape == (2, 1, COND2_PATCH, COND2_PATCH)
    assert nlm_batch["is_nlm_denoised"].tolist() == [True, True]


def test_mixed_real_nlm_batches_collate_in_both_orders():
    base = cond2_base()
    pool = ConcatDataset([
        tds.RealDownstreamDataset(base, patch_size=COND2_PATCH, seed=42),
        tds.NLMDenoisedDownstreamDataset(base, patch_size=COND2_PATCH, seed=42),
    ])
    n_real = len(base)

    # Order matters for default_collate: the failing case is NLM-first.
    for order in ([0, n_real], [n_real, 0]):
        batch = next(iter(cond2_mixed_loader(pool, order)))
        assert batch["image"].shape == (2, 1, COND2_PATCH, COND2_PATCH)
        assert batch["label"].shape == (2, COND2_PATCH, COND2_PATCH)
        assert batch["is_nlm_denoised"].tolist() == [index >= n_real for index in order]
        assert sorted(batch) == sorted(COND2_SAMPLE_KEYS)


def test_cond2_seed42_schedule_second_batch_collates():
    # Batch 1 (schedule indices [8:16]) is the batch that raised
    # KeyError: 'is_nlm_denoised'. Collate it, not merely inspect its first index.
    # Real half holds 780 items, so NLM occupies the real pool's index range.
    base = cond2_base(n=COND2_POOL_REAL)
    pool = ConcatDataset([
        tds.RealDownstreamDataset(base, patch_size=COND2_PATCH, seed=42),
        tds.NLMDenoisedDownstreamDataset(base, patch_size=COND2_PATCH, seed=42),
    ])
    schedule = tds.build_exact_schedule(COND2_POOL_REAL, COND2_POOL_REAL,
                                       20000, 20000, 42, 40000)
    second = schedule[8:16]
    assert second[0] >= COND2_POOL_REAL, "fixture no longer exercises the NLM-first case"

    batch = next(iter(cond2_mixed_loader(pool, second)))
    assert batch["image"].shape == (8, 1, COND2_PATCH, COND2_PATCH)
    assert batch["label"].shape == (8, COND2_PATCH, COND2_PATCH)
    assert batch["is_nlm_denoised"].tolist() == [
        index >= COND2_POOL_REAL for index in second]
    assert any(batch["is_nlm_denoised"].tolist())
    assert not all(batch["is_nlm_denoised"].tolist())

    # Batch 0 (a real-first batch) must still collate too.
    first = next(iter(cond2_mixed_loader(pool, schedule[0:8])))
    assert first["image"].shape == (8, 1, COND2_PATCH, COND2_PATCH)


def test_nlm_flag_does_not_change_image_or_label_contents():
    real_base = cond2_base()
    nlm_base = cond2_base()
    real = tds.RealDownstreamDataset(real_base, patch_size=COND2_PATCH, seed=42)
    nlm = tds.NLMDenoisedDownstreamDataset(nlm_base, patch_size=COND2_PATCH, seed=42)

    real_sample, nlm_sample = real[0], nlm[0]

    # Same base index, same seed, same patch coordinates: the label is derived
    # from the full-dose reference and must be bit-identical.
    assert torch.equal(real_sample["label"], nlm_sample["label"])
    assert real_sample["label"].shape == (COND2_PATCH, COND2_PATCH)
    assert real_sample["label"].dtype == torch.long
    assert real_sample["image"].shape == (1, COND2_PATCH, COND2_PATCH)
    assert nlm_sample["image"].shape == (1, COND2_PATCH, COND2_PATCH)

    # The flag is metadata only: NLM denoising changes the input image, and the
    # degraded real image must not be identical to it.
    assert not torch.equal(real_sample["image"], nlm_sample["image"])
