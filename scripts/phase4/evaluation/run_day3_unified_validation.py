"""Day 3 — Unified full-slice validation script for all nine MedRestore Gen restoration arms.

Establishes one consistent 100-sample validation protocol on the frozen validation cohort:
  - Validation patients (5): <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> (20 samples/patient)
  - Dose conditions (2): sim_dose_10pct (50 samples) and sim_dose_25pct (50 samples)
  - Total: 100 samples per arm, 900 total arm evaluations

Evaluated arms (using best validation-selected checkpoints):
  1. A_original_ddim       : Model A checkpoint_step_12500.pt (opt_step=12500), unclipped DDIM (50 steps, eta=0)
  2. A_clipped_raw_eps     : Model A checkpoint_step_12500.pt (opt_step=12500), clipped_raw_eps DDIM (50 steps, eta=0)
  3. B_residual_ddim       : Model B checkpoint_step_12500.pt (opt_step=12500), residual DDIM (50 steps, eta=0)
  4. C_lambda_0.05         : Model C lambda=0.05 best_checkpoint.pt (opt_step=11250), residual DDIM (50 steps, eta=0)
  5. C_lambda_0.10         : Model C lambda=0.10 best_checkpoint.pt (opt_step=11250), residual DDIM (50 steps, eta=0)
  6. P2                    : Baseline P2 best_checkpoint.pt (opt_step=9375), direct regression
  7. P2_sobel_lambda_0.05  : P2 + Sobel lambda=0.05 best_checkpoint.pt (opt_step=9375), direct regression
  8. NLM                   : Baseline P1 Non-Local Means (patch_size=7, patch_distance=11, h_factor=2.0, CPU)
  9. Noisy_input           : Unmodified low-dose degraded input baseline

All nine arms use the exact same sample ordering, deterministic per-sample seeds
(`stable_sample_seed_map(..., base_seed=42)`), and `corrected_restoration_metrics`.
Validation split only — never accesses held-out test images or mutates frozen artifacts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

from scripts.phase4.evaluation.checkpoint_registry import (
    validate_registry,
    verify_registry_hashes,
)
from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics
from scripts.phase4.evaluation.model_adapters import (
    ModelAdapterError,
    NLMAdapter,
    require_cuda,
)
from scripts.phase4.evaluation.real_data_adapter import (
    MANIFEST_PATH,
    MANIFEST_SHA256,
    VAL_PATIENTS,
    validation_adapter,
)
from scripts.phase4.evaluation.run_day2_model_a_clipped_test import (
    ddim_sample_clipped_raw_eps,
)
from scripts.phase4.evaluation.test_guards import (
    TEST_PATIENTS,
    assert_tensor_contract,
    verify_file_sha256,
)
from scripts.phase4.evaluation.test_inventory import (
    sample_key,
    stable_sample_seed_map,
)
from scripts.phase4.evaluation.validation_runner import (
    ValidationRunnerError,
    assert_validation_adapter,
)
from scripts.phase4.models.variants import (
    BaselineP2_DirectRegressionUNet,
    ModelA_ConditionalDDPM,
    ModelB_ConditionalResidualDDPM,
    ModelC_ContourResidualDDPM,
)

DEFAULT_OUTPUT_DIR = "logs/phase4/day3_unified_validation"
DEFAULT_DEVICE = "cuda:0"
DEFAULT_NUM_STEPS = 50
DEFAULT_BASE_SEED = 42

PROTOCOL_PATH = "configs/phase4/frozen_evaluation_protocol.json"
PROTOCOL_SHA256 = "1ccdaaeab2d84c945bffef768b7d2fa1bfe452133a21aa94d7cde8a53010d1a0"
SPLIT_PATH = "datasets/manifests/patient_split.csv"
SPLIT_SHA256 = "dcf5ac6717399c1ddcf148e2e5baa2ca622407a00759f4398253204c9f6ab787"

PROTECTED_OUTPUT_DIRS = (
    "logs/phase4/phase4_11_6_full_validation",
    "logs/phase4/phase4_12_test_restoration",
    "logs/phase4/phase4_13_test_downstream",
    "logs/phase4/test_model_b",
    "logs/phase4/test_model_a_clipped_ddim",
    "logs/phase4/test_p2_sobel_lambda_0.05_run2",
    "logs/phase4/model_a",
    "logs/phase4/model_b",
    "logs/phase4/model_c",
    "logs/phase4/model_c_lambda_0.05",
    "logs/phase4/baseline_p1",
    "logs/phase4/baseline_p2",
    "logs/phase4/p2_sobel_lambda_0.05_run2",
)

EXPECTED_PATIENTS = ("<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>")
EXPECTED_DOSES = ("sim_dose_10pct", "sim_dose_25pct")
EXPECTED_SAMPLES_PER_ARM = 100
EXPECTED_DIFFUSION_PARAMS = 8276993
EXPECTED_P2_PARAMS = 8259905


@dataclass(frozen=True)
class UnifiedArmSpec:
    name: str
    family: str
    checkpoint_path: Optional[str]
    checkpoint_sha256: Optional[str]
    expected_opt_step: Optional[int]
    expected_microbatch: Optional[int]
    expected_params: int
    lambda_contour: Optional[float]
    sampling_description: str
    requires_cuda: bool


UNIFIED_ARM_SPECS: tuple[UnifiedArmSpec, ...] = (
    UnifiedArmSpec(
        name="A_original_ddim",
        family="model_a_unclipped",
        checkpoint_path="checkpoints/phase4/model_a/checkpoint_step_12500.pt",
        checkpoint_sha256="f809de3bcb90bace801d2dc36de2b144983c79e222861f239e35e22911512b83",
        expected_opt_step=12500,
        expected_microbatch=100000,
        expected_params=EXPECTED_DIFFUSION_PARAMS,
        lambda_contour=None,
        sampling_description="ModelA_ConditionalDDPM unclipped DDIM (50 steps, eta=0.0, FP32)",
        requires_cuda=True,
    ),
    UnifiedArmSpec(
        name="A_clipped_raw_eps",
        family="model_a_clipped_raw_eps",
        checkpoint_path="checkpoints/phase4/model_a/checkpoint_step_12500.pt",
        checkpoint_sha256="f809de3bcb90bace801d2dc36de2b144983c79e222861f239e35e22911512b83",
        expected_opt_step=12500,
        expected_microbatch=100000,
        expected_params=EXPECTED_DIFFUSION_PARAMS,
        lambda_contour=None,
        sampling_description="ModelA_ConditionalDDPM clipped_raw_eps DDIM (x0 clamped [-1,1] per step, raw eps_pred kept, 50 steps, eta=0.0, FP32)",
        requires_cuda=True,
    ),
    UnifiedArmSpec(
        name="B_residual_ddim",
        family="model_b_residual",
        checkpoint_path="checkpoints/phase4/model_b/checkpoint_step_12500.pt",
        checkpoint_sha256="5b08088e899848cea3db20a8becdfa35ee5be29cfaf985fbbd80d895ebb3235b",
        expected_opt_step=12500,
        expected_microbatch=100000,
        expected_params=EXPECTED_DIFFUSION_PARAMS,
        lambda_contour=None,
        sampling_description="ModelB_ConditionalResidualDDPM residual DDIM (50 steps, eta=0.0, FP32)",
        requires_cuda=True,
    ),
    UnifiedArmSpec(
        name="C_lambda_0.05",
        family="model_c",
        checkpoint_path="checkpoints/phase4/model_c_lambda_0.05/best_checkpoint.pt",
        checkpoint_sha256="97254fc07152cbc9da5bc761634e61a89cef59f14e8e5d7e072f8cbe5d027f59",
        expected_opt_step=11250,
        expected_microbatch=90000,
        expected_params=EXPECTED_DIFFUSION_PARAMS,
        lambda_contour=0.05,
        sampling_description="ModelC_ContourResidualDDPM (lambda=0.05) residual DDIM (50 steps, eta=0.0, FP32)",
        requires_cuda=True,
    ),
    UnifiedArmSpec(
        name="C_lambda_0.10",
        family="model_c",
        checkpoint_path="checkpoints/phase4/model_c/best_checkpoint.pt",
        checkpoint_sha256="64a2306d1f0a5a67e85e072c8db5d93f06a0c8b4dab2a9db536a5227194fa319",
        expected_opt_step=11250,
        expected_microbatch=90000,
        expected_params=EXPECTED_DIFFUSION_PARAMS,
        lambda_contour=0.10,
        sampling_description="ModelC_ContourResidualDDPM (lambda=0.10) residual DDIM (50 steps, eta=0.0, FP32)",
        requires_cuda=True,
    ),
    UnifiedArmSpec(
        name="P2",
        family="p2",
        checkpoint_path="checkpoints/phase4/baseline_p2/best_checkpoint.pt",
        checkpoint_sha256="3e17e29f619597d503407e186f09101cb972ed2b381826d9b67eb7b4564d23d0",
        expected_opt_step=9375,
        expected_microbatch=75000,
        expected_params=EXPECTED_P2_PARAMS,
        lambda_contour=0.0,
        sampling_description="BaselineP2_DirectRegressionUNet single-pass L1 regression (FP32)",
        requires_cuda=True,
    ),
    UnifiedArmSpec(
        name="P2_sobel_lambda_0.05",
        family="p2_sobel",
        checkpoint_path="checkpoints/phase4/p2_sobel_lambda_0.05_run2/best_checkpoint.pt",
        checkpoint_sha256="daba29ad1a1a7eacc4ead60d26ac859139641afe058b2b2690db01f00b35cd44",
        expected_opt_step=9375,
        expected_microbatch=75000,
        expected_params=EXPECTED_P2_PARAMS,
        lambda_contour=0.05,
        sampling_description="BaselineP2_DirectRegressionUNet trained with L1 + 0.05*Sobel single-pass regression (FP32)",
        requires_cuda=True,
    ),
    UnifiedArmSpec(
        name="NLM",
        family="nlm",
        checkpoint_path=None,
        checkpoint_sha256=None,
        expected_opt_step=None,
        expected_microbatch=None,
        expected_params=0,
        lambda_contour=None,
        sampling_description="BaselineP1_NonLocalMeans (patch_size=7, patch_distance=11, h_factor=2.0, fast_mode=True, CPU)",
        requires_cuda=False,
    ),
    UnifiedArmSpec(
        name="Noisy_input",
        family="noisy",
        checkpoint_path=None,
        checkpoint_sha256=None,
        expected_opt_step=None,
        expected_microbatch=None,
        expected_params=0,
        lambda_contour=None,
        sampling_description="Unmodified degraded low-dose input baseline",
        requires_cuda=False,
    ),
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Day 3 unified 100-sample validation evaluation across all nine MedRestore Gen restoration arms."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Isolated output directory for Day 3 validation results. Default: {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="CUDA device string for neural models (CPU fallback is disabled). Default: cuda:0.",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=DEFAULT_NUM_STEPS,
        help="Deterministic DDIM sampling steps (eta=0.0) for diffusion arms. Default: 50.",
    )
    return parser.parse_args(argv)


def _is_same_or_nested_path(candidate: str, protected: str) -> bool:
    cand_norm = os.path.normcase(os.path.realpath(os.path.abspath(candidate)))
    prot_norm = os.path.normcase(os.path.realpath(os.path.abspath(protected)))
    try:
        common = os.path.commonpath([cand_norm, prot_norm])
        return common == prot_norm or common == cand_norm
    except ValueError:
        return False


def validate_cli_args(args: argparse.Namespace) -> tuple[str, str, int]:
    output_dir = (args.output_dir or "").strip()
    if not output_dir:
        raise ValueError("--output_dir must be a non-empty directory path.")
    for protected in PROTECTED_OUTPUT_DIRS:
        if _is_same_or_nested_path(output_dir, protected):
            raise ValueError(
                f"--output_dir {output_dir!r} overlaps protected directory {protected!r}; "
                "choose an isolated output directory."
            )
    if os.path.exists(output_dir):
        if not os.path.isdir(output_dir):
            raise ValueError(f"--output_dir {output_dir!r} exists and is a file, not a directory.")
        if os.listdir(output_dir):
            raise ValueError(
                f"--output_dir {output_dir!r} already exists and is non-empty; "
                "refusing to overwrite or mix with previous artifacts."
            )

    num_steps = int(args.num_steps)
    if num_steps < 1 or num_steps > 1000:
        raise ValueError(f"--num_steps must be within [1, 1000]; got {num_steps}")

    device_str = (args.device or "").strip()
    if not device_str.startswith("cuda"):
        raise ModelAdapterError(
            f"--device must be a CUDA device (e.g., 'cuda:0'); CPU fallback is disabled (got {device_str!r})."
        )
    if ":" in device_str:
        suffix = device_str.split(":", 1)[1]
        if not suffix.isdigit():
            raise ValueError(f"Invalid CUDA device specification: {device_str!r}")
        dev_idx = int(suffix)
        if torch.cuda.is_available() and dev_idx >= torch.cuda.device_count():
            raise ModelAdapterError(
                f"Requested CUDA device index {dev_idx}, but only {torch.cuda.device_count()} CUDA device(s) available."
            )

    return output_dir, device_str, num_steps


def verify_selected_checkpoints(arm_specs: Sequence[UnifiedArmSpec] = UNIFIED_ARM_SPECS) -> list[dict]:
    """Verify SHA-256 and saved step metadata for every learned Day 3 checkpoint without loading test data."""
    records = []
    for spec in arm_specs:
        if spec.checkpoint_path is None:
            records.append(
                {
                    "arm": spec.name,
                    "family": spec.family,
                    "checkpoint_path": None,
                    "sha256": None,
                    "opt_step": None,
                    "microbatch": None,
                    "trainable_parameters": 0,
                    "sampling_description": spec.sampling_description,
                }
            )
            continue

        actual_sha = verify_file_sha256(
            spec.checkpoint_path,
            spec.checkpoint_sha256,
            label=f"checkpoint {spec.name}",
        )
        payload = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ModelAdapterError(f"Checkpoint {spec.checkpoint_path} lacks 'model_state_dict'.")
        actual_step = payload.get("opt_step")
        actual_mb = payload.get("microbatch")
        if int(actual_step) != int(spec.expected_opt_step):
            raise ModelAdapterError(
                f"{spec.name} checkpoint opt_step mismatch: expected {spec.expected_opt_step}, got {actual_step}"
            )
        if int(actual_mb) != int(spec.expected_microbatch):
            raise ModelAdapterError(
                f"{spec.name} checkpoint microbatch mismatch: expected {spec.expected_microbatch}, got {actual_mb}"
            )
        cfg = payload.get("config", {})
        if spec.family == "model_c":
            cfg_lambda = cfg.get("lambda_contour")
            if cfg_lambda is None or abs(float(cfg_lambda) - float(spec.lambda_contour)) > 1e-6:
                raise ModelAdapterError(
                    f"{spec.name} lambda_contour mismatch: expected {spec.lambda_contour}, got {cfg_lambda}"
                )
        if spec.family == "p2_sobel":
            cfg_lambda = cfg.get("lambda_contour")
            if cfg_lambda is None or abs(float(cfg_lambda) - float(spec.lambda_contour)) > 1e-6:
                raise ModelAdapterError(
                    f"{spec.name} lambda_contour mismatch: expected {spec.lambda_contour}, got {cfg_lambda}"
                )

        records.append(
            {
                "arm": spec.name,
                "family": spec.family,
                "checkpoint_path": spec.checkpoint_path,
                "size_bytes": os.path.getsize(spec.checkpoint_path),
                "sha256": actual_sha,
                "opt_step": int(actual_step),
                "microbatch": int(actual_mb),
                "val_metric_value": float(payload.get("val_loss", payload.get("val_total_loss"))),
                "best_val_loss": float(payload.get("best_val_loss")),
                "trainable_parameters": spec.expected_params,
                "sampling_description": spec.sampling_description,
            }
        )
    return records


def build_arm_runner(
    spec: UnifiedArmSpec,
    device: torch.device,
    num_steps: int,
) -> tuple[Any, Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]]:
    """Verify, instantiate, load, and return (model_obj, restore_fn(noisy, dose_fraction, seed))."""
    if spec.family == "noisy":
        def _noisy_fn(noisy: torch.Tensor, dose_fraction: torch.Tensor, seed: int) -> torch.Tensor:
            assert_tensor_contract(noisy, shape=(1, 512, 512), name="noisy")
            return noisy.detach().cpu().clone()

        return None, _noisy_fn

    if spec.family == "nlm":
        nlm = NLMAdapter()

        def _nlm_fn(noisy: torch.Tensor, dose_fraction: torch.Tensor, seed: int) -> torch.Tensor:
            assert_tensor_contract(noisy, shape=(1, 512, 512), name="noisy")
            out = nlm.denoise(noisy)
            assert_tensor_contract(out, shape=(1, 512, 512), name="restored[NLM]")
            return out.detach().cpu()

        return nlm, _nlm_fn

    if spec.checkpoint_path is None or spec.checkpoint_sha256 is None:
        raise ModelAdapterError(f"Learned arm {spec.name} is missing checkpoint metadata.")

    verify_file_sha256(spec.checkpoint_path, spec.checkpoint_sha256, label=f"checkpoint {spec.name}")
    payload = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=False)
    if int(payload.get("opt_step", -1)) != int(spec.expected_opt_step):
        raise ModelAdapterError(f"{spec.name} opt_step mismatch on load.")

    if spec.family in ("model_a_unclipped", "model_a_clipped_raw_eps"):
        model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000)
    elif spec.family == "model_b_residual":
        model = ModelB_ConditionalResidualDDPM(base_ch=64, time_dim=128, num_timesteps=1000)
    elif spec.family == "model_c":
        model = ModelC_ContourResidualDDPM(
            base_ch=64,
            time_dim=128,
            num_timesteps=1000,
            lambda_contour=float(spec.lambda_contour),
        )
    elif spec.family in ("p2", "p2_sobel"):
        model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False)
    else:
        raise ModelAdapterError(f"Unsupported arm family {spec.family!r}")

    total_params = sum(p.numel() for p in model.parameters())
    if total_params != spec.expected_params:
        raise ModelAdapterError(
            f"{spec.name} parameter count mismatch: expected {spec.expected_params}, got {total_params}"
        )

    model.load_state_dict(payload["model_state_dict"], strict=True)
    model = model.to(device).eval()

    def _learned_fn(noisy: torch.Tensor, dose_fraction: torch.Tensor, seed: int) -> torch.Tensor:
        assert_tensor_contract(noisy, shape=(1, 512, 512), name="noisy")
        if not torch.is_tensor(dose_fraction) or dose_fraction.numel() != 1:
            raise ModelAdapterError("dose_fraction must be a 1-element tensor")

        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.synchronize(device)

        y = noisy.unsqueeze(0).to(device)
        d = dose_fraction.reshape(1).to(device)
        with torch.no_grad():
            if spec.family in ("p2", "p2_sobel"):
                out = model.restore(y, d)
            elif spec.family == "model_a_clipped_raw_eps":
                out = ddim_sample_clipped_raw_eps(model, y, d, num_steps=int(num_steps), eta=0.0)
            else:
                out = model.restore(y, d, num_steps=int(num_steps), use_ddim=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        if not torch.is_tensor(out) or tuple(out.shape) != (1, 1, 512, 512):
            raise ModelAdapterError(
                f"{spec.name} output shape {tuple(getattr(out, 'shape', ()))} != (1, 1, 512, 512)"
            )
        out_cpu = out.squeeze(0).detach().cpu()
        assert_tensor_contract(out_cpu, shape=(1, 512, 512), name=f"restored[{spec.name}]")
        return out_cpu

    return model, _learned_fn


def _validate_validation_inventory(adapter) -> tuple[dict, dict]:
    assert_validation_adapter(adapter)
    records = list(adapter.records)
    if len(records) != EXPECTED_SAMPLES_PER_ARM:
        raise ValidationRunnerError(
            f"Expected {EXPECTED_SAMPLES_PER_ARM} validation records, found {len(records)}"
        )

    for r in records:
        pid = str(r["patient_id"])
        if pid in TEST_PATIENTS or pid not in EXPECTED_PATIENTS:
            raise ValidationRunnerError(f"Illegal patient ID in validation adapter: {pid}")
        if str(r["split"]) != "val":
            raise ValidationRunnerError(f"Illegal split {r['split']!r} in validation adapter")

    keys = [sample_key(str(r["patient_id"]), int(r["slice_index"]), str(r["dose_condition"])) for r in records]
    if len(set(keys)) != EXPECTED_SAMPLES_PER_ARM:
        raise ValidationRunnerError("Duplicate composite sample keys found in validation inventory.")

    patient_counts = defaultdict(int)
    dose_counts = defaultdict(int)
    for _, _, dose in keys:
        dose_counts[dose] += 1
    for pid, _, _ in keys:
        patient_counts[pid] += 1

    if dict(dose_counts) != {"sim_dose_10pct": 50, "sim_dose_25pct": 50}:
        raise ValidationRunnerError(f"Unexpected validation dose distribution: {dict(dose_counts)}")
    if dict(patient_counts) != {p: 20 for p in EXPECTED_PATIENTS}:
        raise ValidationRunnerError(f"Unexpected validation patient counts: {dict(patient_counts)}")

    seed_map = stable_sample_seed_map(records, base_seed=DEFAULT_BASE_SEED)
    inventory = {
        "split": "val",
        "patients": list(EXPECTED_PATIENTS),
        "n_records": len(records),
        "patient_counts": {p: patient_counts[p] for p in EXPECTED_PATIENTS},
        "dose_counts": dict(dose_counts),
        "n_unique_keys": len(set(keys)),
    }
    return inventory, seed_map


def _write_csv(path: str, rows: Sequence[Mapping]) -> None:
    if not rows:
        raise ValidationRunnerError(f"Refusing to write empty CSV table: {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")


def aggregate_and_verify_outputs(
    rows: Sequence[Mapping],
    output_dir: str,
    expected_arms: Sequence[str],
    expected_samples_per_arm: int = EXPECTED_SAMPLES_PER_ARM,
    expected_patients: tuple[str, ...] = EXPECTED_PATIENTS,
    expected_doses: tuple[str, ...] = EXPECTED_DOSES,
    arm_wall_times: Optional[Mapping[str, float]] = None,
) -> dict:
    """Enforce exact completeness and key parity across all arms and write unified summaries."""
    expected_total = len(expected_arms) * expected_samples_per_arm
    if len(rows) != expected_total:
        raise ValidationRunnerError(
            f"Incomplete unified validation: expected {expected_total} total rows, found {len(rows)}."
        )

    by_arm_rows: dict[str, list[Mapping]] = defaultdict(list)
    for idx, r in enumerate(rows):
        if r.get("status") != "ok":
            raise ValidationRunnerError(f"Non-ok row status at index {idx}: {r.get('status')!r}")
        pid = str(r.get("patient_id"))
        if pid in TEST_PATIENTS:
            raise ValidationRunnerError(f"Test patient {pid} appeared in validation output row {idx}!")
        by_arm_rows[str(r["arm"])].append(r)

    if list(by_arm_rows.keys()) != list(expected_arms) and set(by_arm_rows.keys()) != set(expected_arms):
        raise ValidationRunnerError(
            f"Arm set mismatch: expected {list(expected_arms)}, got {sorted(by_arm_rows.keys())}"
        )

    reference_keys = None
    per_patient_count_expected = expected_samples_per_arm // len(expected_patients)
    per_dose_count_expected = expected_samples_per_arm // len(expected_doses)

    for arm in expected_arms:
        arows = by_arm_rows[arm]
        if len(arows) != expected_samples_per_arm:
            raise ValidationRunnerError(
                f"Arm {arm} has {len(arows)} rows; expected {expected_samples_per_arm}."
            )
        arm_keys = [str(r["sample_key"]) for r in arows]
        if len(set(arm_keys)) != expected_samples_per_arm:
            raise ValidationRunnerError(f"Duplicate sample keys in arm {arm}.")
        if reference_keys is None:
            reference_keys = set(arm_keys)
        elif set(arm_keys) != reference_keys:
            raise ValidationRunnerError(f"Sample key mismatch between {expected_arms[0]} and {arm}.")

        p_counts = defaultdict(int)
        d_counts = defaultdict(int)
        for r in arows:
            p_counts[str(r["patient_id"])] += 1
            d_counts[str(r["dose_condition"])] += 1
        if set(p_counts.keys()) != set(expected_patients) or any(
            v != per_patient_count_expected for v in p_counts.values()
        ):
            raise ValidationRunnerError(f"Unbalanced patient counts for {arm}: {dict(p_counts)}")
        if set(d_counts.keys()) != set(expected_doses) or any(
            v != per_dose_count_expected for v in d_counts.values()
        ):
            raise ValidationRunnerError(f"Unbalanced dose counts for {arm}: {dict(d_counts)}")

    exclude_cols = {
        "sample_id", "sample_key", "patient_id", "slice_index", "dose_condition",
        "sample_seed", "arm", "dose_fraction", "status", "psnr_body_status",
        "psnr_global_status", "outside_body_status", "fcr_boundary_policy",
        "psnr_body_perfect", "boundary_policy", "inference_time_sec",
    }

    def _is_num(val: Any) -> bool:
        try:
            float(val)
            return True
        except (TypeError, ValueError):
            return False

    candidate_cols = [k for k in rows[0].keys() if k not in exclude_cols]
    metrics_list = [
        k for k in candidate_cols
        if all(_is_num(r.get(k)) or r.get(k) in ("", None) for r in rows[:min(len(rows), 20)])
    ]

    def _mean_or_none(vals: Sequence[Any]) -> Optional[float]:
        clean = [float(v) for v in vals if v not in ("", None)]
        return float(np.mean(clean)) if clean else None

    def _sd_or_none(vals: Sequence[Any]) -> Optional[float]:
        clean = [float(v) for v in vals if v not in ("", None)]
        return float(np.std(clean, ddof=1)) if len(clean) > 1 else None

    patient_summary = {}
    patient_table_rows = []
    arm_summary_rows = []
    dose_summary = {}

    for arm in expected_arms:
        arows = by_arm_rows[arm]
        by_patient = defaultdict(list)
        by_dose = defaultdict(list)
        for r in arows:
            by_patient[str(r["patient_id"])].append(r)
            by_dose[str(r["dose_condition"])].append(r)

        p_means = {}
        for pid in sorted(expected_patients):
            prs = by_patient[pid]
            pm = {m: _mean_or_none([r.get(m) for r in prs]) for m in metrics_list}
            pm["n_samples"] = len(prs)
            p_means[pid] = pm
            patient_table_rows.append({"arm": arm, "patient_id": pid, **pm})

        pb_mean = {}
        pb_sd = {}
        sample_mean = {}
        for m in metrics_list:
            pvals = [p_means[pid][m] for pid in expected_patients if p_means[pid][m] is not None]
            pb_mean[m] = float(np.mean(pvals)) if pvals else None
            pb_sd[m] = float(np.std(pvals, ddof=1)) if len(pvals) > 1 else None
            sample_mean[m] = _mean_or_none([r.get(m) for r in arows])

        slice_times = [float(r["inference_time_sec"]) for r in arows if r.get("inference_time_sec") is not None]
        patient_summary[arm] = {
            "n_samples": len(arows),
            "n_patients": len(expected_patients),
            "sample_mean": sample_mean,
            "patient_balanced_mean": pb_mean,
            "patient_balanced_sd": pb_sd,
            "per_patient": p_means,
            "mean_slice_sec": _mean_or_none(slice_times),
            "wall_time_sec": float(arm_wall_times[arm]) if arm_wall_times and arm in arm_wall_times else None,
        }

        dose_summary[arm] = {}
        for dc in sorted(expected_doses):
            drs = by_dose[dc]
            dm = {m: _mean_or_none([r.get(m) for r in drs]) for m in metrics_list}
            dm["n_samples"] = len(drs)
            dose_summary[arm][dc] = dm

        arm_row = {
            "arm": arm,
            "n_samples": len(arows),
            "n_patients": len(expected_patients),
            "psnr_body_mse_db": pb_mean.get("psnr_body_mse_db"),
            "psnr_body_mse_db_patient_sd": pb_sd.get("psnr_body_mse_db"),
            "ssim_body_windowed": pb_mean.get("ssim_body_windowed"),
            "ssim_body_windowed_patient_sd": pb_sd.get("ssim_body_windowed"),
            "ssim_bgfilled": pb_mean.get("ssim_bgfilled"),
            "ssim_global": pb_mean.get("ssim_global"),
            "mae_body_hu": pb_mean.get("mae_body_hu"),
            "mae_body_hu_patient_sd": pb_sd.get("mae_body_hu"),
            "mae_outside_body_hu": pb_mean.get("mae_outside_body_hu"),
            "mae_outside_body_hu_patient_sd": pb_sd.get("mae_outside_body_hu"),
            "contour_mae_sobel": pb_mean.get("contour_mae_sobel"),
            "contour_mae_sobel_patient_sd": pb_sd.get("contour_mae_sobel"),
            "fcr_t015_d2": pb_mean.get("fcr_t015_d2"),
            "fcr_t015_d2_patient_sd": pb_sd.get("fcr_t015_d2"),
            "psnr_global_db": pb_mean.get("psnr_global_db"),
            "rmse_body_hu": pb_mean.get("rmse_body_hu"),
            "rmse_outside_body_hu": pb_mean.get("rmse_outside_body_hu"),
            "mean_slice_sec": _mean_or_none(slice_times),
            "wall_time_sec": float(arm_wall_times[arm]) if arm_wall_times and arm in arm_wall_times else None,
        }
        arm_summary_rows.append(arm_row)

    _write_csv(os.path.join(output_dir, "restoration_per_sample.csv"), rows)
    _write_csv(os.path.join(output_dir, "restoration_by_arm_summary.csv"), arm_summary_rows)
    _write_csv(os.path.join(output_dir, "per_patient_by_arm.csv"), patient_table_rows)
    _write_json(os.path.join(output_dir, "patient_balanced_summary.json"), patient_summary)
    _write_json(os.path.join(output_dir, "per_dose_summary.json"), dose_summary)
    _write_json(os.path.join(output_dir, "metrics_list.json"), metrics_list)

    return {
        "total_rows": len(rows),
        "n_arms": len(expected_arms),
        "n_unique_sample_keys": len(reference_keys) if reference_keys else 0,
        "arms": arm_summary_rows,
        "patient_summary": patient_summary,
        "dose_summary": dose_summary,
    }


def run_unified_validation(
    adapter,
    output_dir: str,
    arm_runners: Optional[Sequence[tuple[UnifiedArmSpec, Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]]]] = None,
    device: Optional[torch.device] = None,
    num_steps: int = DEFAULT_NUM_STEPS,
    checkpoint_audit: Optional[list[dict]] = None,
    expected_patients: tuple[str, ...] = EXPECTED_PATIENTS,
    expected_doses: tuple[str, ...] = EXPECTED_DOSES,
    expected_samples_per_arm: int = EXPECTED_SAMPLES_PER_ARM,
) -> dict:
    """Execute the unified validation pipeline over an explicitly supplied validation adapter."""
    assert_validation_adapter(adapter)
    records = list(adapter.records)
    seed_map = stable_sample_seed_map(records, base_seed=DEFAULT_BASE_SEED)
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    failures = []
    arm_wall_times = {}
    arm_names = []

    if arm_runners is not None:
        specs_and_runners = list(arm_runners)
        iter_items = [(spec, None, fn) for spec, fn in specs_and_runners]
    else:
        iter_items = [(spec, spec, None) for spec in UNIFIED_ARM_SPECS]

    for spec, build_spec, provided_fn in iter_items:
        arm_names.append(spec.name)
        t_arm0 = time.perf_counter()
        model_obj = None
        if provided_fn is None:
            if device is None:
                raise ModelAdapterError("CUDA device must be supplied when loading real models.")
            model_obj, restore_fn = build_arm_runner(build_spec, device=device, num_steps=num_steps)
        else:
            restore_fn = provided_fn

        print(f"[ARM START] {spec.name} ({len(adapter)} samples)", flush=True)
        for idx in range(len(adapter)):
            sample = adapter[idx]
            pid = str(sample["patient_id"])
            if pid in TEST_PATIENTS:
                raise ValidationRunnerError(f"Test patient {pid} reached validation loop!")
            assert_tensor_contract(sample["noisy"], shape=(1, 512, 512), name="noisy")
            assert_tensor_contract(sample["full"], shape=(1, 512, 512), name="full")

            key_tuple = sample_key(pid, int(sample["slice_index"]), str(sample["dose_condition"]))
            key_str = "%s|%d|%s" % key_tuple
            seed = int(seed_map[key_tuple])

            try:
                t0 = time.perf_counter()
                restored = restore_fn(sample["noisy"], sample["dose_fraction"], seed)
                infer_sec = time.perf_counter() - t0
                assert_tensor_contract(restored, shape=(1, 512, 512), name=f"restored[{spec.name}]")

                metrics = corrected_restoration_metrics(
                    restored.squeeze(0).numpy(),
                    sample["full"].squeeze(0).numpy(),
                    include_windowed_ssim=True,
                )
                row = {
                    "sample_id": str(sample["sample_id"]),
                    "sample_key": key_str,
                    "patient_id": pid,
                    "slice_index": int(sample["slice_index"]),
                    "dose_condition": str(sample["dose_condition"]),
                    "dose_fraction": float(sample["dose_fraction"].item()),
                    "sample_seed": seed,
                    "arm": spec.name,
                    "status": "ok",
                    "inference_time_sec": float(infer_sec),
                }
                row.update(metrics)
                rows.append(row)
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    {
                        "sample_id": str(sample.get("sample_id")),
                        "sample_key": key_str,
                        "patient_id": pid,
                        "slice_index": int(sample["slice_index"]),
                        "dose_condition": str(sample["dose_condition"]),
                        "sample_seed": seed,
                        "arm": spec.name,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

        arm_wall_times[spec.name] = time.perf_counter() - t_arm0
        print(
            f"[ARM DONE]  {spec.name} in {arm_wall_times[spec.name]:.1f}s "
            f"(failures={sum(1 for f in failures if f['arm'] == spec.name)})",
            flush=True,
        )
        if model_obj is not None:
            del model_obj
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if failures:
        _write_csv(os.path.join(output_dir, "restoration_failures.csv"), failures)
        raise ValidationRunnerError(
            f"{len(failures)} validation inference failure(s) occurred; see restoration_failures.csv"
        )

    agg = aggregate_and_verify_outputs(
        rows=rows,
        output_dir=output_dir,
        expected_arms=arm_names,
        expected_samples_per_arm=expected_samples_per_arm,
        expected_patients=expected_patients,
        expected_doses=expected_doses,
        arm_wall_times=arm_wall_times,
    )

    manifest_payload = {
        "mode": "day3_unified_full_slice_validation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "split": "val",
        "validation_patients": list(expected_patients),
        "dose_conditions": list(expected_doses),
        "samples_per_arm": expected_samples_per_arm,
        "arms": arm_names,
        "total_valid_rows": agg["total_rows"],
        "n_unique_sample_keys_per_arm": agg["n_unique_sample_keys"],
        "seed_policy": f"stable_sample_seed_map(records, base_seed={DEFAULT_BASE_SEED})",
        "ddim_config": {
            "num_timesteps": 1000,
            "num_steps": int(num_steps),
            "eta": 0.0,
            "precision": "float32",
            "batch_size": 1,
            "device": str(device) if device is not None else "synthetic",
        },
        "nlm_config": {
            "patch_size": 7,
            "patch_distance": 11,
            "h_factor": 2.0,
            "fast_mode": True,
            "noise_estimator": "skimage.restoration.estimate_sigma",
            "input_scaling": "[-1,1] -> [0,1] -> [-1,1] clipped to [-1,1]",
            "device": "cpu",
        },
        "metric_definitions": {
            "psnr_body_mse_db": "10*log10(2.0^2 / mean((pred - ref)^2 over ref_HU > -900))",
            "ssim_body_windowed": "skimage_ssim(ref, pred, data_range=2.0, full=True, win_size=7) over unfilled body windows with center inside body_mask, interior margin >= 3px, min_body_fraction >= 0.5",
            "ssim_bgfilled": "legacy background-filled SSIM (non-body set to -1.0 in both pred and ref) retained for historical cross-reference only",
            "ssim_global": "whole-image 512x512 SSIM on raw [-1, 1] arrays",
            "mae_body_hu": "mean(|pred_HU - ref_HU|) over ref_HU > -900",
            "mae_outside_body_hu": "mean(|pred_HU - ref_HU|) over ref_HU <= -900",
            "contour_mae_sobel": "mean(|Sobel_reflect(pred_norm) - Sobel_reflect(ref_norm)|) across all 512x512 pixels",
            "fcr_t015_d2": "fraction of reflect-padded predicted Sobel edges > 0.15 with Euclidean distance > 2 px from nearest reference edge > 0.15",
        },
        "checkpoints": checkpoint_audit,
        "arm_wall_times_sec": arm_wall_times,
        "test_cohort_accessed": False,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(device) if device is not None and torch.cuda.is_available() else None,
        },
    }
    _write_json(os.path.join(output_dir, "unified_validation_manifest.json"), manifest_payload)
    return {"aggregation": agg, "manifest": manifest_payload}


def main(argv=None) -> None:
    os.chdir(ROOT)
    args = parse_args(argv)
    output_dir, device_str, num_steps = validate_cli_args(args)

    # 1. Verify protected baseline hashes and 22-checkpoint registry before touching data
    verify_file_sha256(PROTOCOL_PATH, PROTOCOL_SHA256, label="frozen protocol")
    verify_file_sha256(SPLIT_PATH, SPLIT_SHA256, label="patient split")
    verify_file_sha256(MANIFEST_PATH, MANIFEST_SHA256, label="dataset manifest")
    validate_registry()
    mismatches = verify_registry_hashes()
    if mismatches:
        raise ModelAdapterError(f"Frozen checkpoint registry verification failed: {mismatches}")
    print("PROTECTED FILES OK: protocol, split, manifest, and 22 registry checkpoints untouched")

    # 2. Verify all selected Day 3 best-validation checkpoints before running
    checkpoint_audit = verify_selected_checkpoints(UNIFIED_ARM_SPECS)
    print(f"CHECKPOINTS OK: verified metadata and SHA-256 for {len(checkpoint_audit)} arms")

    # 3. Require CUDA and build validation-only adapter (no test access)
    device = require_cuda(device_str)
    print(f"DEVICE OK: {device} ({torch.cuda.get_device_name(device)})")

    adapter = validation_adapter(cache_shards=True)
    inventory, _ = _validate_validation_inventory(adapter)
    print(
        f"VALIDATION INVENTORY OK: {inventory['n_records']} samples | "
        f"patients={inventory['patients']} | doses={inventory['dose_counts']}"
    )

    result = run_unified_validation(
        adapter=adapter,
        output_dir=output_dir,
        device=device,
        num_steps=num_steps,
        checkpoint_audit=checkpoint_audit,
    )

    # 4. Post-run integrity checks
    verify_file_sha256(PROTOCOL_PATH, PROTOCOL_SHA256, label="frozen protocol (post-run)")
    verify_file_sha256(SPLIT_PATH, SPLIT_SHA256, label="patient split (post-run)")
    verify_file_sha256(MANIFEST_PATH, MANIFEST_SHA256, label="dataset manifest (post-run)")
    post_mismatches = verify_registry_hashes()
    if post_mismatches:
        raise ModelAdapterError(f"Post-run registry check failed: {post_mismatches}")

    for fn in os.listdir(output_dir):
        fpath = os.path.join(output_dir, fn)
        if os.path.isfile(fpath) and fn.endswith((".csv", ".json")):
            with open(fpath, "r", encoding="utf-8", errors="replace") as handle:
                content = handle.read()
            for test_pid in TEST_PATIENTS:
                if test_pid in content:
                    raise ValidationRunnerError(
                        f"Test patient identifier {test_pid} unexpectedly found in {fpath}"
                    )

    print(
        f"COMPLETE: {result['aggregation']['total_rows']} valid rows across "
        f"{result['aggregation']['n_arms']} arms -> {output_dir}"
    )


if __name__ == "__main__":
    main()
