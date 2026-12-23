"""Day 2 — Additive held-out test evaluation script for Model A with Clipped DDIM.

Evaluates the existing frozen Model A checkpoint (`checkpoints/phase4/model_a/checkpoint_step_12500.pt`)
on the frozen 100-sample held-out test cohort (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>;
50 sim_dose_10pct and 50 sim_dose_25pct) using deterministic 50-step DDIM (eta=0.0),
FP32, batch size 1, cuda:0, and the literal `clipped_raw_eps` per-step x_0 clamping
method without modifying `scripts/phase4/models/diffusion.py` or retraining Model A.

CLIPPING METHOD (`clipped_raw_eps`):
At every reverse DDIM step:
  1. Predict `eps_pred` with `model.unet([x_t, y], t_curr, d)`.
  2. Compute `x_0_pred = (x_t - sqrt(1 - alpha_bar_curr) * eps_pred) / sqrt(alpha_bar_curr)`.
  3. Clamp `x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)`.
  4. Retain the original `eps_pred` for `dir_xt = sqrt(1 - alpha_bar_prev) * eps_pred`.
  5. Update `x_t = sqrt(alpha_bar_prev) * x_0_pred + dir_xt`.

IMPORTANT SCIENTIFIC STATUS:
This is an additional post-freeze exploratory evaluation on a held-out test cohort
that was already evaluated in Phase 4.12. Results must be recorded as exploratory
and must NOT be reported as a new independent confirmatory test.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

from scripts.phase4.evaluation.checkpoint_registry import (
    validate_registry,
    verify_registry_hashes,
)
from scripts.phase4.evaluation.model_adapters import (
    ModelAdapterError,
    require_cuda,
)
from scripts.phase4.evaluation.real_data_adapter import (
    MANIFEST_PATH,
    MANIFEST_SHA256,
    ManifestDatasetAdapter,
)
from scripts.phase4.evaluation.test_guards import (
    GRANT_ENV_VAR,
    TEST_PATIENTS,
    TestAccessError,
    load_test_grant,
    require_grant_matches,
    verify_file_sha256,
    verify_patient_rows,
)
from scripts.phase4.evaluation.test_inventory import (
    FORBIDDEN_PATIENTS,
    sample_key,
    stable_sample_seed_map,
    validate_test_inventory,
)
from scripts.phase4.evaluation.test_runner import ArmSpec, run_restoration_test
from scripts.phase4.models.variants import ModelA_ConditionalDDPM

ARM_NAME = "A_clipped_raw_eps"
DEFAULT_CHECKPOINT = "checkpoints/phase4/model_a/checkpoint_step_12500.pt"
DEFAULT_SHA256 = "f809de3bcb90bace801d2dc36de2b144983c79e222861f239e35e22911512b83"
DEFAULT_OUTPUT_DIR = "logs/phase4/test_model_a_clipped_ddim"
DEFAULT_NUM_STEPS = 50
DEFAULT_DEVICE = "cuda:0"

PROTOCOL_PATH = "configs/phase4/frozen_evaluation_protocol.json"
PROTOCOL_SHA256 = "1ccdaaeab2d84c945bffef768b7d2fa1bfe452133a21aa94d7cde8a53010d1a0"
GRANT_PATH = "configs/phase4/test_access_grant.json"
TOKEN_FILE_PATH = ".test_access_token"

PROTECTED_OUTPUT_DIRS = (
    "logs/phase4/phase4_12_test_restoration",
    "logs/phase4/phase4_13_test_downstream",
    "logs/phase4/test_model_b",
)
EXPECTED_MODEL_A_PARAMS = 8276993
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Day 2 exploratory held-out test evaluation for Model A with per-step clipped DDIM (clipped_raw_eps)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help="Path to the trained Model A checkpoint (.pt).",
    )
    parser.add_argument(
        "--expected_sha256",
        type=str,
        default=DEFAULT_SHA256,
        help="Expected 64-hex-character SHA-256 digest of the Model A checkpoint.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Isolated output directory for Model A clipped DDIM metrics and summaries.",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=DEFAULT_NUM_STEPS,
        help="Number of deterministic DDIM sampling steps (eta=0.0). Default: 50.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="CUDA device string (CPU fallback is disabled). Default: cuda:0.",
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


def validate_cli_args(args: argparse.Namespace) -> tuple[str, str, str, int, str]:
    checkpoint_path = (args.checkpoint or "").strip()
    if not checkpoint_path:
        raise ValueError("--checkpoint must be a non-empty file path.")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Model A checkpoint file not found: {checkpoint_path}")

    expected_sha256 = (args.expected_sha256 or "").strip().lower()
    if not _SHA256_RE.match(expected_sha256):
        raise ValueError(
            f"--expected_sha256 must be a valid 64-character hex SHA-256 string; got {args.expected_sha256!r}"
        )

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
                "refusing to mix or overwrite prior artifacts."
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

    return checkpoint_path, expected_sha256, output_dir, num_steps, device_str


def load_model_a(checkpoint_path: str, expected_sha256: str, device: torch.device) -> ModelA_ConditionalDDPM:
    verify_file_sha256(checkpoint_path, expected_sha256, label="checkpoint A")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ModelAdapterError(f"Checkpoint {checkpoint_path} does not contain 'model_state_dict'.")

    model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000)
    total_params = sum(p.numel() for p in model.parameters())
    if total_params != EXPECTED_MODEL_A_PARAMS:
        raise ModelAdapterError(
            f"Model A parameter count mismatch: expected {EXPECTED_MODEL_A_PARAMS}, got {total_params}"
        )

    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise ModelAdapterError(f"Model A state_dict load failed: {exc}") from exc

    return model.to(device).eval()


@torch.no_grad()
def ddim_sample_clipped_raw_eps(
    model: ModelA_ConditionalDDPM,
    y: torch.Tensor,
    d: torch.Tensor,
    num_steps: int = 50,
    eta: float = 0.0,
) -> torch.Tensor:
    """Deterministic DDIM reverse sampling with per-step x_0_pred clamping to [-1.0, 1.0].

    Matches `GaussianDiffusion.ddim_sample` (`is_residual=False`, `eta=0.0`) except
    that at every reverse step `x_0_pred` is clamped to `[-1.0, 1.0]` before
    computing the next `x_t`, while retaining the original `eps_pred` in `dir_xt`.
    """
    if float(eta) != 0.0:
        raise ValueError(f"Deterministic DDIM requires eta=0.0; got {eta}")

    diffusion = model.diffusion
    b, _, h, w = y.shape
    device = y.device
    x_t = torch.randn(b, 1, h, w, device=device, dtype=torch.float32)

    times = torch.linspace(0, diffusion.num_timesteps - 1, num_steps).long().to(device)
    times_prev = torch.cat([torch.tensor([-1], device=device, dtype=torch.long), times[:-1]])

    for i in reversed(range(num_steps)):
        t_curr = torch.full((b,), times[i], device=device, dtype=torch.long)
        t_prev = times_prev[i]

        model_input = torch.cat([x_t, y], dim=1)
        eps_pred = model.unet(model_input, t_curr, d)

        alpha_bar_curr = diffusion._extract(diffusion.alphas_cumprod, t_curr, x_t.shape)
        x_0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)
        x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

        if t_prev >= 0:
            t_prev_tensor = torch.full((b,), t_prev, device=device, dtype=torch.long)
            alpha_bar_prev = diffusion._extract(diffusion.alphas_cumprod, t_prev_tensor, x_t.shape)
        else:
            alpha_bar_prev = torch.ones_like(alpha_bar_curr)

        dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
        x_t = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt

    return torch.clamp(x_t, -1.0, 1.0)


def run_model_a_clipped(
    model: ModelA_ConditionalDDPM,
    noisy: torch.Tensor,
    dose_fraction: torch.Tensor,
    seed: int,
    device: torch.device,
    num_steps: int = 50,
) -> torch.Tensor:
    """Execute one seeded Model A Clipped DDIM call with strict tensor contracts."""
    if tuple(noisy.shape) != (1, 512, 512):
        raise ModelAdapterError(f"noisy shape {tuple(noisy.shape)} != (1, 512, 512)")
    if noisy.dtype != torch.float32:
        raise ModelAdapterError(f"noisy dtype {noisy.dtype} != float32")
    if not torch.isfinite(noisy).all():
        raise ModelAdapterError("noisy contains non-finite values")

    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        torch.cuda.synchronize(device)

    y = noisy.unsqueeze(0).to(device)
    d = dose_fraction.reshape(1).to(device)
    out = ddim_sample_clipped_raw_eps(model, y, d, num_steps=int(num_steps), eta=0.0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    if not torch.is_tensor(out) or tuple(out.shape) != (1, 1, 512, 512):
        raise ModelAdapterError(f"model output shape {tuple(getattr(out, 'shape', ()))} != (1, 1, 512, 512)")
    if out.dtype != torch.float32:
        raise ModelAdapterError(f"model output dtype {out.dtype} != float32")
    if not torch.isfinite(out).all():
        raise ModelAdapterError("model output contains non-finite values")
    return out.detach().cpu()


def _aggregate_outputs(
    output_dir: str,
    expected_records: int = 100,
    expected_patients: tuple[str, ...] = tuple(sorted(TEST_PATIENTS)),
    expected_doses: tuple[str, ...] = ("sim_dose_10pct", "sim_dose_25pct"),
) -> list[str]:
    per_sample_path = os.path.join(output_dir, "restoration_per_sample.csv")
    with open(per_sample_path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise RuntimeError(f"No rows found in {per_sample_path}")
    if len(rows) != expected_records:
        raise RuntimeError(
            f"Incomplete evaluation in {per_sample_path}: expected {expected_records} records, found {len(rows)}."
        )

    seen_keys = set()
    patient_counts = defaultdict(int)
    dose_counts = defaultdict(int)
    for idx, r in enumerate(rows):
        if r.get("status") != "ok":
            raise RuntimeError(
                f"Row {idx} in {per_sample_path} has non-ok status {r.get('status')!r}; "
                "refusing to aggregate failed or partial evaluation."
            )
        skey = r.get("sample_key")
        if not skey or skey in seen_keys:
            raise RuntimeError(f"Duplicate or missing sample_key at row {idx}: {skey!r}")
        seen_keys.add(skey)
        patient_counts[r.get("patient_id")] += 1
        dose_counts[r.get("dose_condition")] += 1

    if set(patient_counts.keys()) != set(expected_patients):
        raise RuntimeError(
            f"Patient set mismatch in {per_sample_path}: expected {sorted(expected_patients)}, "
            f"got {sorted(patient_counts.keys())}."
        )
    if expected_records % len(expected_patients) == 0:
        expected_per_patient = expected_records // len(expected_patients)
        bad_patients = {p: c for p, c in patient_counts.items() if c != expected_per_patient}
        if bad_patients:
            raise RuntimeError(
                f"Unbalanced patient counts in {per_sample_path} (expected {expected_per_patient} each): {bad_patients}"
            )

    if set(dose_counts.keys()) != set(expected_doses):
        raise RuntimeError(
            f"Dose condition mismatch in {per_sample_path}: expected {sorted(expected_doses)}, "
            f"got {sorted(dose_counts.keys())}."
        )
    if expected_records % len(expected_doses) == 0:
        expected_per_dose = expected_records // len(expected_doses)
        bad_doses = {d: c for d, c in dose_counts.items() if c != expected_per_dose}
        if bad_doses:
            raise RuntimeError(
                f"Unbalanced dose counts in {per_sample_path} (expected {expected_per_dose} each): {bad_doses}"
            )

    exclude_agg = {
        "sample_id", "sample_key", "patient_id", "slice_index", "dose_condition",
        "sample_seed", "arm", "dose_fraction", "status", "psnr_body_status",
        "psnr_global_status", "outside_body_status", "fcr_boundary_policy",
        "psnr_body_perfect", "boundary_policy",
    }

    def _is_num(val) -> bool:
        try:
            float(val)
            return True
        except (ValueError, TypeError):
            return False

    candidate_cols = [k for k in rows[0].keys() if k not in exclude_agg]
    metrics_list = [
        m for m in candidate_cols
        if all(_is_num(r.get(m)) or r.get(m) in ("", None) for r in rows[:5])
    ]

    def mean_or_none(vals):
        clean = [float(v) for v in vals if v not in ("", None)]
        return float(np.mean(clean)) if clean else None

    patient_agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        patient_agg[r["arm"]][r["patient_id"]].append(r)

    patient_summary = {}
    for arm in sorted(patient_agg):
        p_means = {}
        for pid in sorted(patient_agg[arm]):
            rs = patient_agg[arm][pid]
            p_means[pid] = {m: mean_or_none([r.get(m) for r in rs]) for m in metrics_list}
            p_means[pid]["n_samples"] = len(rs)

        arm_mean = {}
        for m in metrics_list:
            vals = [p_means[pid][m] for pid in p_means if p_means[pid][m] is not None]
            arm_mean[m] = float(np.mean(vals)) if vals else None
            arm_mean[m + "_n_patients_finite"] = len(vals)

        patient_summary[arm] = {
            "per_patient": p_means,
            "patient_balanced_mean": arm_mean,
            "n_patients": len(p_means),
        }

    with open(os.path.join(output_dir, "patient_balanced_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(patient_summary, handle, indent=2, default=str)

    dose_summary = defaultdict(lambda: defaultdict(list))
    for r in rows:
        dose_summary[r["arm"]][r["dose_condition"]].append(r)

    dose_out = {}
    for arm in sorted(dose_summary):
        dose_out[arm] = {}
        for dc in sorted(dose_summary[arm]):
            rs_all = dose_summary[arm][dc]
            sm = {m: mean_or_none([r.get(m) for r in rs_all]) for m in metrics_list}
            sm["n_samples"] = len(rs_all)
            dose_out[arm][dc] = sm

    with open(os.path.join(output_dir, "per_dose_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(dose_out, handle, indent=2, default=str)

    fcr_keys = [k for k in rows[0].keys() if k.startswith("fcr_t")]
    fcr_agg = {}
    for arm in sorted({r["arm"] for r in rows}):
        fcr_agg[arm] = {}
        for k in fcr_keys:
            vals = [float(r[k]) for r in rows if r["arm"] == arm and r.get(k) not in ("", None)]
            fcr_agg[arm][k] = float(np.mean(vals)) if vals else None

    with open(os.path.join(output_dir, "fcr_grid_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(fcr_agg, handle, indent=2)

    with open(os.path.join(output_dir, "metrics_list.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics_list, handle, indent=2)

    return metrics_list


def _measure_timing(
    model: ModelA_ConditionalDDPM,
    adapter: ManifestDatasetAdapter,
    seed_map: dict,
    device: torch.device,
    num_steps: int,
    output_dir: str,
) -> dict:
    rep_item = adapter[0]
    rep_image = rep_item["noisy"]
    rep_dose = rep_item["dose_fraction"]
    rep_seed = int(
        seed_map[sample_key(str(rep_item["patient_id"]), int(rep_item["slice_index"]), str(rep_item["dose_condition"]))]
    )

    for _ in range(3):
        run_model_a_clipped(model, rep_image, rep_dose, rep_seed, device, num_steps=num_steps)

    times = []
    for _ in range(5):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        run_model_a_clipped(model, rep_image, rep_dose, rep_seed, device, num_steps=num_steps)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)

    timing = {
        ARM_NAME: {
            "warmup_calls": 3,
            "measured_calls": 5,
            "median_sec": float(np.median(times)),
            "iqr_sec": float(np.percentile(times, 75) - np.percentile(times, 25)),
            "mean_sec": float(statistics.mean(times)),
            "sd_sec": float(statistics.stdev(times)),
            "raw_sec": [float(x) for x in times],
        }
    }
    with open(os.path.join(output_dir, "timing_results.json"), "w", encoding="utf-8") as handle:
        json.dump(timing, handle, indent=2)
    return timing


def main(argv=None) -> None:
    os.chdir(ROOT)
    args = parse_args(argv)
    checkpoint_path, expected_sha256, output_dir, num_steps, device_str = validate_cli_args(args)

    # 1. Verify frozen protocol and dataset manifest before any test access
    verify_file_sha256(PROTOCOL_PATH, PROTOCOL_SHA256, label="frozen protocol")
    verify_file_sha256(MANIFEST_PATH, MANIFEST_SHA256, label="dataset manifest")

    # 2. Enforce two-factor test access authorization
    if not os.environ.get(GRANT_ENV_VAR) and os.path.isfile(TOKEN_FILE_PATH):
        with open(TOKEN_FILE_PATH, "r", encoding="utf-8") as handle:
            os.environ[GRANT_ENV_VAR] = handle.read().strip()

    grant = load_test_grant(GRANT_PATH)
    require_grant_matches(grant, PROTOCOL_SHA256, MANIFEST_SHA256)
    print(f"GRANT OK: {grant.authorization_id} (expires {grant.expires_utc})")

    # 3. Verify frozen 22-checkpoint registry remains completely untouched
    validate_registry()
    mismatches = verify_registry_hashes()
    if mismatches:
        raise ModelAdapterError(f"Frozen checkpoint registry verification failed: {mismatches}")
    print("REGISTRY OK: 22 frozen checkpoints verified untouched")

    # 4. Validate test inventory and deterministic seed map
    adapter = ManifestDatasetAdapter(split="test", patient_ids=sorted(TEST_PATIENTS))
    manifest_rows = list(adapter.records)
    verify_patient_rows(
        manifest_rows,
        split="test",
        allowed_patients=sorted(TEST_PATIENTS),
        forbidden_patients=sorted(FORBIDDEN_PATIENTS),
        require_exact=True,
    )
    inv = validate_test_inventory(manifest_rows)
    if inv["n_records"] != 100:
        raise TestAccessError(f"Expected 100 test records; got {inv['n_records']}")
    seed_map = stable_sample_seed_map(manifest_rows, base_seed=42)
    print(f"INVENTORY OK: {inv['n_records']} records across {inv['patients']} (seeds: {len(seed_map)})")

    # 5. Require CUDA and verify/load frozen Model A checkpoint
    device = require_cuda(device_str)
    print(f"DEVICE OK: {device} ({torch.cuda.get_device_name(device)})")
    model = load_model_a(checkpoint_path, expected_sha256, device)
    print(f"MODEL A LOADED: {checkpoint_path} (SHA-256 {expected_sha256})")

    current_seed = {"value": None}

    def restore_model_a_clipped(image: torch.Tensor, dose: torch.Tensor) -> torch.Tensor:
        seed = current_seed["value"]
        if seed is None:
            raise RuntimeError("Sample seed was not set prior to Model A clipped DDIM inference.")
        out = run_model_a_clipped(
            model,
            image,
            dose,
            int(seed),
            device,
            num_steps=num_steps,
        )
        return out.squeeze(1)  # (1, 512, 512)

    class SeededTestDataset:
        def __init__(self, dataset_adapter, seeds):
            self.adapter = dataset_adapter
            self.seeds = seeds

        def __iter__(self):
            for idx in range(len(self.adapter)):
                item = self.adapter[idx]
                key = sample_key(str(item["patient_id"]), int(item["slice_index"]), str(item["dose_condition"]))
                current_seed["value"] = self.seeds[key]
                out = dict(item)
                out["image"] = item["noisy"]
                out["reference"] = item["full"]
                yield out

    arm = ArmSpec(
        name=ARM_NAME,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=expected_sha256,
        restore_fn=restore_model_a_clipped,
    )

    os.makedirs(output_dir, exist_ok=True)
    # require_registry_match=False enables additive evaluation of arm A_clipped_raw_eps
    # without mutating checkpoint_registry.py, while ArmSpec SHA-256 and all guards hold.
    summary = run_restoration_test(
        dataset=SeededTestDataset(adapter, seed_map),
        arms=[arm],
        output_dir=output_dir,
        grant=grant,
        protocol_sha256=PROTOCOL_SHA256,
        dataset_manifest_sha256=MANIFEST_SHA256,
        manifest_rows=manifest_rows,
        allowed_patients=sorted(TEST_PATIENTS),
        split="test",
        require_exact_inventory=True,
        require_registry_match=False,
        sample_seed_by_key=seed_map,
    )
    if summary.get("attempted") != 100 or summary.get("valid") != 100 or summary.get("failed") != 0:
        raise TestAccessError(
            f"Incomplete Model A clipped DDIM evaluation: attempted={summary.get('attempted')}, "
            f"valid={summary.get('valid')}, failed={summary.get('failed')} (expected 100/100/0)."
        )

    # Record explicit exploratory / non-confirmatory metadata in restoration_summary.json
    summary_path = os.path.join(output_dir, "restoration_summary.json")
    summary["evaluation_status"] = "POST_FREEZE_EXPLORATORY_EVALUATION"
    summary["confirmatory_claim_permitted"] = False
    summary["cohort_prior_exposure_note"] = (
        "Additional exploratory evaluation on the five held-out test patients already evaluated "
        "in Phase 4.12. Must not be reported as a new independent confirmatory test."
    )
    summary["registry_match_enforced"] = False
    summary["registry_bypass_reason"] = (
        "Arm A_clipped_raw_eps evaluates an inference-time clipped DDIM sampler variant using the "
        "registered Model A checkpoint without mutating checkpoint_registry.py or diffusion.py; "
        "explicit ArmSpec SHA-256 verification and all grant/inventory guards remain enforced."
    )
    summary["checkpoint"] = {
        "arm": ARM_NAME,
        "architecture": "ModelA_ConditionalDDPM",
        "path": checkpoint_path,
        "sha256": expected_sha256,
        "trainable_parameters": EXPECTED_MODEL_A_PARAMS,
        "retrained": False,
    }
    summary["sampling_config"] = {
        "sampler": "DDIM",
        "clipping_method": "clipped_raw_eps",
        "x0_clip_range": [-1.0, 1.0],
        "eps_recomputed": False,
        "clipped_every_step": True,
        "num_timesteps": 1000,
        "num_steps": num_steps,
        "eta": 0.0,
        "precision": "float32",
        "batch_size": 1,
        "device": str(device),
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
        handle.write("\n")

    _aggregate_outputs(output_dir)
    _measure_timing(model, adapter, seed_map, device, num_steps, output_dir)
    print(f"COMPLETE: {summary['valid']} valid, {summary['failed']} failed -> {output_dir}")


if __name__ == "__main__":
    main()
