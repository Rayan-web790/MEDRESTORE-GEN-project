"""
MedRestore Gen - Phase 4.11.4 validation-only runner.

This module never accepts a test adapter. It is exercised on the frozen
validation cohort only and writes to a separate validation output directory.
Model inference and metric computation are separate calls.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter
from typing import Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch

from scripts.phase4.evaluation.checkpoint_registry import (
    DOWNSTREAM_CHECKPOINTS,
    RESTORATION_CHECKPOINTS,
)
from scripts.phase4.evaluation.metrics import compute_uncertainty_maps
from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics
from scripts.phase4.evaluation.model_adapters import (
    NLMAdapter,
    load_restoration_model,
    load_segmentation_model,
    require_cuda,
    run_restoration_model,
    run_segmentation_model,
)
from scripts.phase4.evaluation.segmentation_metrics import (
    confusion_matrix,
    metrics_from_patient_confusion,
    patient_balanced_summary,
    pooled_metrics,
)
from scripts.phase4.evaluation.test_inventory import stable_sample_seed_map


class ValidationRunnerError(RuntimeError):
    __test__ = False


def _write_csv(path: str, rows: Sequence[Mapping]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: str, payload: Mapping) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")


def assert_validation_adapter(adapter) -> None:
    if getattr(adapter, "split", None) != "val":
        raise ValidationRunnerError("validation runner refused non-validation adapter")
    if tuple(getattr(adapter, "patient_ids", ())) != ("<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"):
        raise ValidationRunnerError("unexpected validation patient set")


def select_smoke_indices(adapter, per_patient: int = 1) -> list:
    """One or more whole slices per patient, both doses, deterministic."""
    by_patient = {}
    for i, row in enumerate(adapter.records):
        by_patient.setdefault(str(row["patient_id"]), {}).setdefault(
            int(row["slice_index"]), []).append(i)
    indices = []
    for pid in sorted(by_patient):
        slices = sorted(by_patient[pid])[:int(per_patient)]
        for sl in slices:
            indices.extend(by_patient[pid][sl])
    return sorted(indices)


def _mean_or_none(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def run_restoration_validation(adapter,
                               model_names: Sequence[str],
                               output_dir: str,
                               sample_indices: Optional[Sequence[int]] = None,
                               device: str = "cuda:0",
                               require_cuda_device: bool = True,
                               include_nlm: bool = True) -> dict:
    """Fixed-checkpoint validation inference; no selection, tuning, or training."""
    assert_validation_adapter(adapter)
    if not model_names and not include_nlm:
        raise ValidationRunnerError("no arms requested")
    for name in model_names:
        if name not in RESTORATION_CHECKPOINTS:
            raise ValidationRunnerError("unknown restoration model %r" % (name,))

    os.makedirs(output_dir, exist_ok=True)
    target = require_cuda(device) if require_cuda_device else torch.device(device)
    models = {}
    for name in model_names:
        models[name], _ = load_restoration_model(
            name, device=device, require_cuda_device=require_cuda_device)
    nlm = NLMAdapter() if include_nlm else None

    rows = []
    failures = []
    seed_map = stable_sample_seed_map(adapter.records)
    indices = list(sample_indices) if sample_indices is not None else list(range(len(adapter)))

    for idx in indices:
        sample = adapter[int(idx)]
        key = sample["sample_key"]
        seed = int(seed_map[key])
        arms = list(model_names) + (["NLM"] if include_nlm else [])
        for arm in arms:
            try:
                if arm == "NLM":
                    restored = nlm.denoise(sample["noisy"])
                else:
                    restored = run_restoration_model(
                        arm, models[arm], sample["noisy"], sample["dose_fraction"],
                        seed, target, num_steps=50)
                metrics = corrected_restoration_metrics(
                    restored.squeeze(0).numpy(), sample["full"].squeeze(0).numpy())
                row = {
                    "sample_id": sample["sample_id"],
                    "sample_key": "%s|%d|%s" % key,
                    "patient_id": sample["patient_id"],
                    "slice_index": sample["slice_index"],
                    "dose_condition": sample["dose_condition"],
                    "dose_fraction": float(sample["dose_fraction"].item()),
                    "sample_seed": seed,
                    "arm": arm,
                    "status": "ok",
                }
                row.update(metrics)
                rows.append(row)
            except Exception as exc:
                failures.append({
                    "sample_id": sample["sample_id"],
                    "sample_key": "%s|%d|%s" % key,
                    "patient_id": sample["patient_id"],
                    "slice_index": sample["slice_index"],
                    "dose_condition": sample["dose_condition"],
                    "sample_seed": seed,
                    "arm": arm,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })

    _write_csv(os.path.join(output_dir, "restoration_per_sample.csv"), rows)
    if failures:
        _write_csv(os.path.join(output_dir, "restoration_failures.csv"), failures)

    arms = list(model_names) + (["NLM"] if include_nlm else [])
    by_arm = {}
    for arm in arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        by_arm[arm] = {
            "attempted": len(indices),
            "valid": len(arm_rows),
            "failed": len(indices) - len(arm_rows),
            "psnr_body_mse_db_mean": _mean_or_none(r.get("psnr_body_mse_db") for r in arm_rows),
            "mae_body_hu_mean": _mean_or_none(r.get("mae_body_hu") for r in arm_rows),
            "contour_mae_sobel_mean": _mean_or_none(r.get("contour_mae_sobel") for r in arm_rows),
            "n_perfect_body_psnr": sum(1 for r in arm_rows
                                       if r.get("psnr_body_status") == "perfect"),
            "n_empty_body_mask": sum(1 for r in arm_rows
                                      if r.get("psnr_body_status") == "empty_mask"),
        }

    summary = {
        "mode": "validation_only_restoration",
        "split": "val",
        "patients": list(adapter.patient_ids),
        "manifest_sha256": adapter.manifest_sha256,
        "n_samples": len(indices),
        "sample_indices": [int(i) for i in indices],
        "n_arms": len(arms),
        "arms": arms,
        "by_arm": by_arm,
        "failure_policy": "explicit failure rows; no imputation",
        "timing": "not measured in this pass",
    }
    _write_json(os.path.join(output_dir, "restoration_summary.json"), summary)
    return summary


def run_segmentation_validation(adapter,
                                checkpoint_keys: Sequence[tuple],
                                image_provider: Callable[[Mapping, tuple], torch.Tensor],
                                output_dir: str,
                                experiment: str,
                                sample_indices: Optional[Sequence[int]] = None,
                                device: str = "cuda:0",
                                require_cuda_device: bool = True) -> dict:
    """Evaluate fixed segmentation checkpoints with per-patient confusion matrices."""
    assert_validation_adapter(adapter)
    if experiment not in ("downstream_augmentation", "restoration_utility"):
        raise ValidationRunnerError("unknown segmentation experiment %r" % (experiment,))
    os.makedirs(output_dir, exist_ok=True)

    from scripts.phase4.training.train_downstream_segmentation import derive_compartment_labels

    models = {}
    for key in checkpoint_keys:
        if (str(key[0]), int(key[1])) not in DOWNSTREAM_CHECKPOINTS:
            raise ValidationRunnerError("unregistered checkpoint %s" % (key,))
        models[(str(key[0]), int(key[1]))], _ = load_segmentation_model(
            str(key[0]), int(key[1]), device=device,
            require_cuda_device=require_cuda_device)

    indices = list(sample_indices) if sample_indices is not None else list(range(len(adapter)))
    confusions = {}
    failures = []
    attempted = 0
    valid = 0
    for idx in indices:
        sample = adapter[int(idx)]
        label = derive_compartment_labels(sample["full"])
        for key in checkpoint_keys:
            k = (str(key[0]), int(key[1]))
            attempted += 1
            try:
                image = image_provider(sample, k)
                pred = run_segmentation_model(models[k], image, torch.device(device)
                                              if require_cuda_device else torch.device(device))
                cm = confusion_matrix(pred.numpy(), label.numpy())
                ck = (k[0], k[1], sample["patient_id"])
                confusions[ck] = confusions.get(ck, np.zeros((4, 4), dtype=np.float64)) + cm
                valid += 1
            except Exception as exc:
                failures.append({
                    "sample_id": sample["sample_id"],
                    "patient_id": sample["patient_id"],
                    "condition": k[0], "seed": k[1],
                    "error_type": type(exc).__name__, "error": str(exc),
                })

    per_patient = []
    for (condition, seed, pid), cm in sorted(confusions.items()):
        m = metrics_from_patient_confusion(cm)
        row = {"condition": condition, "seed": seed, "patient_id": pid,
               "experiment": experiment}
        row.update(m)
        per_patient.append(row)
    if not per_patient:
        if failures:
            _write_csv(os.path.join(output_dir, "segmentation_failures.csv"), failures)
        raise ValidationRunnerError("no valid segmentation results")

    condition_rows = []
    for key in checkpoint_keys:
        condition, seed = str(key[0]), int(key[1])
        rows = [r for r in per_patient
                if r["condition"] == condition and r["seed"] == seed]
        summary = patient_balanced_summary(rows, metric="macro_dice")
        out = {"experiment": experiment, "condition": condition, "seed": seed}
        out.update(summary)
        if rows:
            pooled = pooled_metrics([
                confusions[(condition, seed, r["patient_id"])] for r in rows
            ])
            out["pooled_macro_dice"] = pooled["macro_dice"]
            out["pooled_pixel_accuracy"] = pooled["pixel_accuracy"]
            out["n_patients"] = pooled["n_patients"]
        else:
            # A fully failed checkpoint stays visible instead of vanishing.
            out["pooled_macro_dice"] = None
            out["pooled_pixel_accuracy"] = None
            out["n_patients"] = 0
        condition_rows.append(out)

    _write_csv(os.path.join(output_dir, "segmentation_per_patient.csv"), per_patient)
    _write_csv(os.path.join(output_dir, "segmentation_by_condition_seed.csv"), condition_rows)
    if failures:
        _write_csv(os.path.join(output_dir, "segmentation_failures.csv"), failures)

    summary = {
        "mode": "validation_only_segmentation",
        "experiment": experiment,
        "split": "val",
        "patients": list(adapter.patient_ids),
        "manifest_sha256": adapter.manifest_sha256,
        "n_samples": len(indices),
        "attempted": attempted,
        "valid": valid,
        "failed": len(failures),
        "checkpoints": [{"condition": k[0], "seed": k[1]} for k in checkpoint_keys],
        "endpoint": "patient-balanced macro Dice on HU-threshold-derived four-class compartment pseudo-labels",
        "pooled_reported_separately": True,
    }
    _write_json(os.path.join(output_dir, "segmentation_summary.json"), summary)
    return summary


def run_restoration_utility_validation(adapter,
                                       checkpoint_key: tuple,
                                       output_dir: str,
                                       sample_indices: Optional[Sequence[int]] = None,
                                       device: str = "cuda:0",
                                       require_cuda_device: bool = True) -> dict:
    """Restoration utility experiment: one fixed segmenter for all input arms.

    All arms use the same checkpoint and the same validation samples. No
    segmenter training, fine-tuning, or arm-specific adaptation occurs.
    """
    assert_validation_adapter(adapter)
    arms = ("noisy", "NLM", "P2", "A", "C_lambda_0.05", "C_lambda_0.10")
    key = (str(checkpoint_key[0]), int(checkpoint_key[1]))
    if key != ("real_only", 42):
        raise ValidationRunnerError("restoration utility segmenter must be real_only/42")
    os.makedirs(output_dir, exist_ok=True)

    from scripts.phase4.training.train_downstream_segmentation import derive_compartment_labels
    seg_model, target = load_segmentation_model(
        key[0], key[1], device=device, require_cuda_device=require_cuda_device)
    restoration_models = {}
    for name in ("P2", "A", "C_lambda_0.05", "C_lambda_0.10"):
        restoration_models[name], _ = load_restoration_model(
            name, device=device, require_cuda_device=require_cuda_device)
    nlm = NLMAdapter()

    indices = list(sample_indices) if sample_indices is not None else list(range(len(adapter)))
    seed_map = stable_sample_seed_map(adapter.records)
    confusions = {}
    failures = []
    attempted = 0
    valid = 0
    for idx in indices:
        sample = adapter[int(idx)]
        seed = int(seed_map[sample["sample_key"]])
        label = derive_compartment_labels(sample["full"])
        for arm in arms:
            attempted += 1
            try:
                if arm == "noisy":
                    image = sample["noisy"]
                elif arm == "NLM":
                    image = nlm.denoise(sample["noisy"])
                else:
                    image = run_restoration_model(
                        arm, restoration_models[arm], sample["noisy"],
                        sample["dose_fraction"], seed, target, num_steps=50).squeeze(0)
                pred = run_segmentation_model(seg_model, image, target)
                cm = confusion_matrix(pred.numpy(), label.numpy())
                ck = (arm, sample["patient_id"])
                confusions[ck] = confusions.get(ck, np.zeros((4, 4), dtype=np.float64)) + cm
                valid += 1
            except Exception as exc:
                failures.append({
                    "sample_id": sample["sample_id"], "arm": arm,
                    "patient_id": sample["patient_id"],
                    "error_type": type(exc).__name__, "error": str(exc),
                })

    per_patient = []
    for (arm, pid), cm in sorted(confusions.items()):
        m = metrics_from_patient_confusion(cm)
        row = {"experiment": "restoration_utility", "arm": arm, "patient_id": pid}
        row.update(m)
        per_patient.append(row)
    if not per_patient:
        if failures:
            _write_csv(os.path.join(output_dir, "segmentation_failures.csv"), failures)
        raise ValidationRunnerError("no valid restoration utility results")

    arm_rows = []
    for arm in arms:
        rows = [r for r in per_patient if r["arm"] == arm]
        summary = patient_balanced_summary(rows, metric="macro_dice")
        out = {"experiment": "restoration_utility", "arm": arm}
        out.update(summary)
        if rows:
            pooled = pooled_metrics([confusions[(arm, r["patient_id"])] for r in rows])
            out["pooled_macro_dice"] = pooled["macro_dice"]
            out["pooled_pixel_accuracy"] = pooled["pixel_accuracy"]
            out["n_patients"] = pooled["n_patients"]
        else:
            # A fully failed arm is reported explicitly, never pooled from zero rows.
            out["pooled_macro_dice"] = None
            out["pooled_pixel_accuracy"] = None
            out["n_patients"] = 0
        arm_rows.append(out)

    _write_csv(os.path.join(output_dir, "segmentation_per_patient.csv"), per_patient)
    _write_csv(os.path.join(output_dir, "segmentation_by_arm.csv"), arm_rows)
    if failures:
        _write_csv(os.path.join(output_dir, "segmentation_failures.csv"), failures)
    summary = {
        "mode": "validation_only_restoration_utility",
        "experiment": "restoration_utility",
        "split": "val",
        "patients": list(adapter.patient_ids),
        "manifest_sha256": adapter.manifest_sha256,
        "n_samples": len(indices),
        "arms": list(arms),
        "segmenter": {"condition": key[0], "seed": key[1]},
        "attempted": attempted,
        "valid": valid,
        "failed": len(failures),
        "retrain_segmenter": False,
        "fine_tune_segmenter": False,
        "endpoint": "patient-balanced macro Dice on HU-threshold-derived four-class compartment pseudo-labels",
    }
    _write_json(os.path.join(output_dir, "segmentation_summary.json"), summary)
    return summary


def measure_model_only_latency(name: str,
                               model,
                               sample: Mapping,
                               device: torch.device,
                               warmup: int = 3,
                               repeats: int = 5) -> dict:
    """Synchronized model-only latency; no data loading or metrics."""
    seed = 42
    for _ in range(int(warmup)):
        run_restoration_model(name, model, sample["noisy"], sample["dose_fraction"],
                              seed, device, num_steps=50)
    times = []
    for _ in range(int(repeats)):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        run_restoration_model(name, model, sample["noisy"], sample["dose_fraction"],
                              seed, device, num_steps=50)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times)
    return {
        "arm": name,
        "scope": "model-only inference latency",
        "warmup_calls": int(warmup),
        "measured_calls": int(repeats),
        "median_sec": float(np.median(arr)),
        "iqr_sec": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "mean_sec": float(arr.mean()),
        "sd_sec": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def measure_nlm_latency(sample: Mapping, warmup: int = 3, repeats: int = 5) -> dict:
    """Separate CPU NLM timing; never compared directly with GPU model latency."""
    model = NLMAdapter()
    for _ in range(int(warmup)):
        model.denoise(sample["noisy"])
    times = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        model.denoise(sample["noisy"])
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times)
    return {
        "arm": "NLM",
        "scope": "CPU single-thread NLM inference latency",
        "warmup_calls": int(warmup),
        "measured_calls": int(repeats),
        "median_sec": float(np.median(arr)),
        "iqr_sec": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "mean_sec": float(arr.mean()),
        "sd_sec": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def run_uncertainty_validation(adapter,
                               sample_index: int,
                               model_name: str = "C_lambda_0.05",
                               k: int = 5,
                               device: str = "cuda:0",
                               require_cuda_device: bool = True) -> dict:
    """K-sample initial-latent variability for C lambda=.05 only.

    Terminology: stochastic sampling variability under initial-latent
    perturbation, not calibrated predictive uncertainty.
    """
    assert_validation_adapter(adapter)
    if model_name != "C_lambda_0.05":
        raise ValidationRunnerError("uncertainty workflow is restricted to C_lambda_0.05")
    if k != 5:
        raise ValidationRunnerError("uncertainty workflow requires K=5")
    model, target = load_restoration_model(model_name, device=device,
                                            require_cuda_device=require_cuda_device)
    sample = adapter[int(sample_index)]
    samples = []
    for j in range(k):
        samples.append(run_restoration_model(
            model_name, model, sample["noisy"], sample["dose_fraction"],
            seed=42 + int(sample_index) + 1000 * j, device=target, num_steps=50))
    mean_map, std_map = compute_uncertainty_maps(samples)
    return {
        "sample_id": sample["sample_id"],
        "sample_key": "%s|%d|%s" % sample["sample_key"],
        "k": k,
        "mean_shape": tuple(mean_map.shape),
        "std_shape": tuple(std_map.shape),
        "std_mean": float(std_map.mean()),
        "terminology": "stochastic sampling variability under initial-latent perturbation",
        "calibrated_predictive_uncertainty": False,
    }
