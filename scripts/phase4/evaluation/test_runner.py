"""
MedRestore Gen - Phase 4.11.2 proposed test runners (NOT EXECUTED).

These runners are dependency-injected: callers supply the dataset iterable and
the model callables. Importing this module does not open any dataset, load any
checkpoint, or create any directory.

Mandatory safeguards enforced here:
  * a two-factor grant (file + environment token) with protocol/manifest hashes;
  * an exact patient whitelist and rejection of train/validation IDs;
  * checkpoint SHA-256 verification before any call;
  * tensor shape/dtype/range/finiteness contracts;
  * hard failure on unexpected patients, split mismatches, or silent omissions;
  * no fallback split, no checkpoint selection, no threshold tuning;
  * restoration and segmentation outputs are written to separate trees.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch

from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics
from scripts.phase4.evaluation.checkpoint_registry import DOWNSTREAM_CHECKPOINTS
from scripts.phase4.evaluation.segmentation_metrics import (
    confusion_matrix,
    metrics_from_patient_confusion,
    patient_balanced_summary,
    pooled_metrics,
)
from scripts.phase4.evaluation.test_guards import (
    TEST_PATIENTS,
    TRAIN_PATIENTS,
    VAL_PATIENTS,
    TestAccessError,
    TestAccessGrant,
    assert_tensor_contract,
    require_grant_matches,
    verify_file_sha256,
    verify_patient_rows,
)
from scripts.phase4.evaluation.test_inventory import (
    InventoryError,
    inventory_index,
    sample_key,
    stable_sample_seed_map,
    validate_test_inventory,
)

FORBIDDEN_PATIENTS = frozenset(TRAIN_PATIENTS | VAL_PATIENTS)


@dataclass(frozen=True)
class ArmSpec:
    name: str
    checkpoint_path: Optional[str]
    checkpoint_sha256: Optional[str]
    restore_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class SegCheckpointSpec:
    condition: str
    seed: int
    checkpoint_path: str
    checkpoint_sha256: str
    predict_fn: Callable[[torch.Tensor], torch.Tensor]


def _write_csv(path: str, rows: Sequence[Mapping]) -> None:
    if not rows:
        raise TestAccessError("refusing to write an empty result table: %s" % path)
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: str, payload: Mapping) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")


def _check_grant_and_patients(grant: TestAccessGrant,
                              protocol_sha256: str,
                              dataset_manifest_sha256: str,
                              manifest_rows: Optional[Iterable[Mapping]],
                              split: str,
                              allowed_patients: Sequence[str],
                              require_exact_inventory: bool = False) -> Optional[dict]:
    require_grant_matches(grant, protocol_sha256, dataset_manifest_sha256)
    if require_exact_inventory and manifest_rows is None:
        raise TestAccessError("exact inventory required but no manifest rows supplied")
    inventory = None
    if manifest_rows is not None:
        rows = list(manifest_rows)
        verify_patient_rows(rows, split=split,
                            allowed_patients=allowed_patients,
                            forbidden_patients=FORBIDDEN_PATIENTS,
                            require_exact=True)
        if require_exact_inventory:
            inventory = validate_test_inventory(rows)
    return inventory


def run_restoration_test(dataset: Iterable[Mapping],
                         arms: Sequence[ArmSpec],
                         output_dir: str,
                         grant: TestAccessGrant,
                         protocol_sha256: str,
                         dataset_manifest_sha256: str,
                         manifest_rows: Optional[Iterable[Mapping]] = None,
                         allowed_patients: Sequence[str] = tuple(TEST_PATIENTS),
                         split: str = "test",
                         require_exact_inventory: bool = False,
                         require_registry_match: bool = False,
                         sample_seed_by_key: Optional[Mapping] = None) -> dict:
    """Run one frozen restoration arm set over an explicitly supplied dataset.

    Dataset items must provide: sample_id, patient_id, slice_index,
    dose_condition, image (1,H,W), reference (1,H,W), dose_fraction scalar.
    Learned arms must provide checkpoint path and SHA-256; noisy/NLM may set both
    to None. No split fallback, checkpoint discovery, or tuning exists.
    """
    if not arms:
        raise TestAccessError("at least one arm is required")
    manifest_list = list(manifest_rows) if manifest_rows is not None else None
    inventory = _check_grant_and_patients(
        grant, protocol_sha256, dataset_manifest_sha256,
        manifest_list, split, allowed_patients, require_exact_inventory)
    manifest_index = inventory_index(manifest_list) if manifest_list is not None else None

    for arm in arms:
        if (arm.checkpoint_path is None) != (arm.checkpoint_sha256 is None):
            raise TestAccessError("arm %s must provide both checkpoint path and sha256, or neither"
                                  % arm.name)
        if arm.checkpoint_path is not None:
            verify_file_sha256(arm.checkpoint_path, arm.checkpoint_sha256,
                               label="checkpoint %s" % arm.name)
        if require_registry_match:
            from scripts.phase4.evaluation.checkpoint_registry import (
                RESTORATION_CHECKPOINTS, restoration_entry)
            if arm.name in RESTORATION_CHECKPOINTS:
                if arm.checkpoint_path is None:
                    raise TestAccessError("learned arm %s has no registered checkpoint" % arm.name)
                entry = restoration_entry(arm.name)
                if entry["path"] != arm.checkpoint_path or entry["sha256"] != arm.checkpoint_sha256:
                    raise TestAccessError("arm %s does not match the fixed registry" % arm.name)
            elif arm.checkpoint_path is not None:
                raise TestAccessError("classical arm %s must not carry a registry checkpoint" % arm.name)

    seed_map = dict(sample_seed_by_key) if sample_seed_by_key is not None else None
    if seed_map is None and manifest_list is not None:
        seed_map = stable_sample_seed_map(manifest_list)

    os.makedirs(output_dir, exist_ok=True)
    rows = []
    failures = []
    attempted = 0
    by_arm = {a.name: {"attempted": 0, "valid": 0, "failed": 0} for a in arms}
    for item in dataset:
        pid = str(item["patient_id"])
        if pid not in grant.patient_ids:
            raise TestAccessError("dataset patient %s is not in the grant" % pid)
        if pid in FORBIDDEN_PATIENTS:
            raise TestAccessError("forbidden patient %s reached the test runner" % pid)
        if "slice_index" not in item or "dose_condition" not in item:
            raise TestAccessError("dataset item must include slice_index and dose_condition")

        key = sample_key(pid, int(item["slice_index"]), str(item["dose_condition"]))
        if manifest_index is not None and key not in manifest_index:
            raise TestAccessError("dataset sample %s has no validated manifest row" % (key,))

        image = item["image"]
        reference = item["reference"]
        dose = item["dose_fraction"]
        assert_tensor_contract(image, shape=(1, 512, 512), name="image")
        assert_tensor_contract(reference, shape=(1, 512, 512), name="reference")
        if not torch.is_tensor(dose) or dose.numel() != 1:
            raise TestAccessError("dose_fraction must be a one-element tensor")
        sample_seed = seed_map.get(key) if seed_map is not None else None

        for arm in arms:
            attempted += 1
            by_arm[arm.name]["attempted"] += 1
            try:
                restored = arm.restore_fn(image, dose)
                assert_tensor_contract(restored, shape=tuple(image.shape),
                                       name="restored[%s]" % arm.name)
                metrics = corrected_restoration_metrics(
                    restored.squeeze(0).detach().cpu().numpy(),
                    reference.squeeze(0).detach().cpu().numpy(),
                )
                row = {
                    "sample_id": item.get("sample_id"),
                    "sample_key": "%s|%d|%s" % key,
                    "patient_id": pid,
                    "slice_index": key[1],
                    "dose_condition": key[2],
                    "sample_seed": sample_seed,
                    "arm": arm.name,
                    "dose_fraction": float(dose.item()),
                    "status": "ok",
                }
                row.update(metrics)
                rows.append(row)
                by_arm[arm.name]["valid"] += 1
            except Exception as exc:  # explicit failure row, never silently dropped
                by_arm[arm.name]["failed"] += 1
                failures.append({
                    "sample_id": item.get("sample_id"),
                    "sample_key": "%s|%d|%s" % key,
                    "patient_id": pid,
                    "slice_index": key[1],
                    "dose_condition": key[2],
                    "sample_seed": sample_seed,
                    "arm": arm.name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })

    per_sample_path = os.path.join(output_dir, "restoration_per_sample.csv")
    failures_path = os.path.join(output_dir, "restoration_failures.csv")
    if failures:
        _write_csv(failures_path, failures)
    if not rows:
        raise TestAccessError("no valid restoration samples; failure table written")
    _write_csv(per_sample_path, rows)

    summary = {
        "mode": "restoration_test",
        "authorization_id": grant.authorization_id,
        "protocol_sha256": protocol_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "patients": sorted(grant.patient_ids),
        "arms": [a.name for a in arms],
        "attempted": attempted,
        "valid": len(rows),
        "failed": len(failures),
        "by_arm": by_arm,
        "inventory": inventory,
        "sample_seed_base": 42,
        "failure_policy": "failures are reported explicitly; no imputation",
        "note": "patient-balanced aggregation is performed by the analysis layer",
    }
    _write_json(os.path.join(output_dir, "restoration_summary.json"), summary)
    if failures:
        raise TestAccessError("%d restoration sample(s) failed; see %s"
                              % (len(failures), failures_path))
    return summary


def run_segmentation_test(dataset: Iterable[Mapping],
                          checkpoints: Sequence[SegCheckpointSpec],
                          output_dir: str,
                          grant: TestAccessGrant,
                          protocol_sha256: str,
                          dataset_manifest_sha256: str,
                          manifest_rows: Optional[Iterable[Mapping]] = None,
                          allowed_patients: Sequence[str] = tuple(TEST_PATIENTS),
                          split: str = "test",
                          require_exact_inventory: bool = False,
                          require_registry_match: bool = False) -> dict:
    """Evaluate frozen segmentation checkpoints with per-patient confusion matrices.

    Dataset items must provide: sample_id, patient_id, slice_index,
    dose_condition, image (1,H,W), label (H,W) with integer pseudo-class ids in
    [0,3]. Predictions are argmax only; no threshold search, checkpoint
    selection, or segmenter training occurs here.
    """
    if not checkpoints:
        raise TestAccessError("at least one checkpoint is required")
    manifest_list = list(manifest_rows) if manifest_rows is not None else None
    inventory = _check_grant_and_patients(
        grant, protocol_sha256, dataset_manifest_sha256,
        manifest_list, split, allowed_patients, require_exact_inventory)
    manifest_index = inventory_index(manifest_list) if manifest_list is not None else None

    for ckpt in checkpoints:
        verify_file_sha256(ckpt.checkpoint_path, ckpt.checkpoint_sha256,
                           label="segmentation checkpoint %s/%s"
                                 % (ckpt.condition, ckpt.seed))
        if require_registry_match:
            key = (str(ckpt.condition), int(ckpt.seed))
            if key not in DOWNSTREAM_CHECKPOINTS:
                raise TestAccessError("unregistered downstream checkpoint %s" % (key,))
            entry = DOWNSTREAM_CHECKPOINTS[key]
            if entry["path"] != ckpt.checkpoint_path or entry["sha256"] != ckpt.checkpoint_sha256:
                raise TestAccessError("segmentation checkpoint %s does not match the registry"
                                      % (key,))

    os.makedirs(output_dir, exist_ok=True)
    # (condition, seed, patient) -> confusion matrix
    confusions = {}
    failed = []
    attempted = 0
    valid = 0
    patients = set()
    by_checkpoint = {
        (c.condition, int(c.seed)): {"attempted": 0, "valid": 0, "failed": 0}
        for c in checkpoints
    }

    for item in dataset:
        pid = str(item["patient_id"])
        if pid not in grant.patient_ids:
            raise TestAccessError("dataset patient %s is not in the grant" % pid)
        if pid in FORBIDDEN_PATIENTS:
            raise TestAccessError("forbidden patient %s reached the test runner" % pid)
        if "slice_index" not in item or "dose_condition" not in item:
            raise TestAccessError("dataset item must include slice_index and dose_condition")
        key = sample_key(pid, int(item["slice_index"]), str(item["dose_condition"]))
        if manifest_index is not None and key not in manifest_index:
            raise TestAccessError("dataset sample %s has no validated manifest row" % (key,))
        patients.add(pid)

        image = item["image"]
        label = item["label"]
        assert_tensor_contract(image, shape=(1, 512, 512), name="image")
        if not torch.is_tensor(label) or tuple(label.shape) != (512, 512):
            raise TestAccessError("label must be a (512,512) tensor")
        if label.dtype not in (torch.int64, torch.int32, torch.uint8):
            raise TestAccessError("label dtype %s is not integer" % label.dtype)
        if int(label.min()) < 0 or int(label.max()) > 3:
            raise TestAccessError("pseudo-label outside [0,3]")

        for ckpt in checkpoints:
            attempted += 1
            by_checkpoint[(ckpt.condition, int(ckpt.seed))]["attempted"] += 1
            try:
                pred = ckpt.predict_fn(image)
                if not torch.is_tensor(pred) or tuple(pred.shape) != (512, 512):
                    raise TestAccessError("prediction must be (512,512)")
                cm_key = (ckpt.condition, int(ckpt.seed), pid)
                cm = confusion_matrix(pred.detach().cpu().numpy(),
                                      label.detach().cpu().numpy())
                confusions[cm_key] = confusions.get(cm_key, np.zeros((4, 4), dtype=np.float64)) + cm
                valid += 1
                by_checkpoint[(ckpt.condition, int(ckpt.seed))]["valid"] += 1
            except Exception as exc:
                by_checkpoint[(ckpt.condition, int(ckpt.seed))]["failed"] += 1
                failed.append({
                    "sample_key": "%s|%d|%s" % key,
                    "patient_id": pid,
                    "condition": ckpt.condition,
                    "seed": int(ckpt.seed),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })

    per_patient_rows = []
    for (condition, seed, pid), cm in sorted(confusions.items()):
        m = metrics_from_patient_confusion(cm)
        row = {"condition": condition, "seed": seed, "patient_id": pid}
        row.update(m)
        per_patient_rows.append(row)
    if not per_patient_rows:
        if failed:
            _write_csv(os.path.join(output_dir, "segmentation_failures.csv"), failed)
        raise TestAccessError("no valid segmentation results")

    condition_rows = []
    for condition in sorted({r["condition"] for r in per_patient_rows}):
        for seed in sorted({r["seed"] for r in per_patient_rows
                            if r["condition"] == condition}):
            rows = [r for r in per_patient_rows
                    if r["condition"] == condition and r["seed"] == seed]
            summary = patient_balanced_summary(rows, metric="macro_dice")
            pooled = pooled_metrics([
                confusions[(condition, seed, r["patient_id"])] for r in rows
            ])
            out = {"condition": condition, "seed": seed}
            out.update(summary)
            out["pooled_macro_dice"] = pooled["macro_dice"]
            out["pooled_pixel_accuracy"] = pooled["pixel_accuracy"]
            out["n_patients"] = pooled["n_patients"]
            condition_rows.append(out)

    _write_csv(os.path.join(output_dir, "segmentation_per_patient.csv"),
               per_patient_rows)
    _write_csv(os.path.join(output_dir, "segmentation_by_condition_seed.csv"),
               condition_rows)
    if failed:
        _write_csv(os.path.join(output_dir, "segmentation_failures.csv"), failed)

    summary = {
        "mode": "segmentation_test",
        "authorization_id": grant.authorization_id,
        "protocol_sha256": protocol_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "patients": sorted(patients),
        "checkpoints": [
            {"condition": c.condition, "seed": int(c.seed),
             "sha256": c.checkpoint_sha256} for c in checkpoints
        ],
        "attempted": attempted,
        "valid": int(valid),
        "failed": len(failed),
        "by_checkpoint": {"%s|seed%d" % k: v for k, v in by_checkpoint.items()},
        "inventory": inventory,
        "endpoint": "patient-balanced macro Dice on HU-threshold-derived pseudo-labels",
        "pseudo_label_term": "HU-threshold-derived four-class compartment pseudo-labels",
        "pooled_reported_separately": True,
    }
    _write_json(os.path.join(output_dir, "segmentation_summary.json"), summary)
    if failed:
        raise TestAccessError("%d segmentation sample(s) failed; see failures.csv"
                              % len(failed))
    return summary
