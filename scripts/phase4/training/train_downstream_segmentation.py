"""
MedRestore Gen - Phase 4.8.9: Downstream CT Attenuation Compartment Segmentation
Script: scripts/phase4/training/train_downstream_segmentation.py

Trains a downstream segmentation U-Net on 4 threshold-derived HU compartments:
  Class 0 Air / Background          HU <= -900
  Class 1 Low-Attenuation / Lung    -900 < HU <= -200
  Class 2 Soft Tissue               -200 < HU <=  200
  Class 3 Bone / High-Attenuation   HU >  200

Six conditions x three seeds = 18 runs, all consuming exactly 5,000 optimizer
steps of batch size 8 (40,000 sample presentations):

  COND_1 real_only               40,000 real       /      0 augmented
  COND_2 real_classical          20,000 real       / 20,000 P1-NLM
  COND_3 synth_0.5x_lambda_0.05  26,667 real       / 13,333 synthetic
  COND_4 synth_1.0x_lambda_0.05  20,000 real       / 20,000 synthetic
  COND_5 synth_0.5x_lambda_0.00  26,667 real       / 13,333 synthetic
  COND_6 synth_1.0x_lambda_0.00  20,000 real       / 20,000 synthetic

Safeguards:
  - Evaluation uses ONLY real, unmodified validation slices (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>,
    <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>; 100 pairs; N=5 patient clusters).
  - ZERO access to the held-out test cohort (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>).
    Every dataset __getitem__ raises TestPartitionViolation on a test patient.
  - Fixed optimizer-step budget. Budget violations raise; they never truncate.
  - Generative data originates exclusively from the 39 training patients.

Protocol authority: configs/phase4/frozen_evaluation_protocol.json
(v1.4.0-amended, SHA-256 5778a71e...96ea0f9). Every hyperparameter used here is
read from that file and validated. The hardcoded constants in this module are
independent cross-checks only; any code/protocol disagreement is a hard error.

PROTOCOL GAPS - values the frozen protocol does not specify. Implemented as
explicitly labelled IMPLEMENTATION_DEFAULT entries and reported in the Phase
4.8.9 audit. None of them overrides a protocol-declared quantity:
  - validation cadence: every 500 optimizer steps (10 interim + 1 final)
  - checkpoint selection: mean_dice_macro, the protocol's first listed metric
  - learning-rate schedule: constant (protocol gives one learning_rate)
  - gradient clipping: none
  - AdamW beta/eps: PyTorch defaults
  - precision float32; device CUDA when available, otherwise CPU

Authorization: the real training loop requires --authorize-training. Without
it the process refuses and exits non-zero. --dry_run builds the real datasets,
runs one forward/backward without any optimizer update, exercises the
validation accumulator on a few slices, and writes no files.

Exit codes: 0 = dry run verified / aggregate written / run completed with all
post-conditions verified; 1 = execution error; 2 = refused without
--authorize-training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.data.patch_sampling import extract_body_patch
from scripts.phase4.models.variants import BaselineP1_NonLocalMeans


# ---------------------------------------------------------------------------
# FROZEN PROTOCOL IDENTITY - a mismatch is fatal, never silently tolerated
# ---------------------------------------------------------------------------
PROTOCOL_PATH = "configs/phase4/frozen_evaluation_protocol.json"
PROTOCOL_SHA256 = (
    "1ccdaaeab2d84c945bffef768b7d2fa1bfe452133a21aa94d7cde8a53010d1a0"
)
PROTOCOL_VERSION = "1.4.2-pretest-candidate"

DATASET_MANIFEST_PATH = "datasets/processed/phase4_multidose/dataset_manifest.csv"
PATIENT_SPLIT_PATH = "datasets/manifests/patient_split.csv"
AUGMENTATION_MANIFEST_PATH = "datasets/manifests/synthetic_augmentation_manifest.csv"
SUBSET_MANIFEST_PATH = "datasets/manifests/synthetic_0.5x_subset_390.csv"
PROVENANCE_PATH = "datasets/manifests/synthetic_source_label_provenance.csv"

LOG_ROOT = os.path.join("logs", "phase4", "downstream_segmentation")
CKPT_ROOT = os.path.join("checkpoints", "phase4", "downstream")

# ---------------------------------------------------------------------------
# FROZEN P1 NON-LOCAL MEANS COMPARATOR (COND_2)
# Cross-checked against COND_2.classical_denoiser in the frozen protocol.
# ---------------------------------------------------------------------------
P1_NLM_CONFIG = {
    "patch_size": 7,
    "patch_distance": 11,
    "h_factor": 2.0,
    "fast_mode": True,
    "library": "scikit-image 0.26.0",
    "noise_estimator": "skimage.restoration.estimate_sigma",
    "input_range_mapping": "[-1,1] -> [0,1] -> NLM -> [-1,1] (clipped)",
    "application": "degraded low-dose training input only",
    "label_source": "original full-dose reference (unmodified)",
    "geometric_augmentation": "none",
}

# Deterministic 0.5x subset rule (COND_3 / COND_5), protocol rule
# balanced_even_slice_v1.
SYNTH_0_5X_POOL_SIZE = 390
SYNTH_0_5X_SUBSET_RULE_ID = "balanced_even_slice_v1"

# ---------------------------------------------------------------------------
# PROTOCOL-DECLARED NOMINAL POOL COMPOSITION (independent cross-check only)
# ---------------------------------------------------------------------------
CONDITION_POOL_SPEC = {
    "real_only":              {"real": 780, "aug": 0,   "total": 780,  "cond_id": "COND_1"},
    "real_classical":         {"real": 780, "aug": 780, "total": 1560, "cond_id": "COND_2"},
    "synth_0.5x_lambda_0.05": {"real": 780, "aug": 390, "total": 1170, "cond_id": "COND_3"},
    "synth_1.0x_lambda_0.05": {"real": 780, "aug": 780, "total": 1560, "cond_id": "COND_4"},
    "synth_0.5x_lambda_0.00": {"real": 780, "aug": 390, "total": 1170, "cond_id": "COND_5"},
    "synth_1.0x_lambda_0.00": {"real": 780, "aug": 780, "total": 1560, "cond_id": "COND_6"},
}

# Presentation budgets implied by the protocol ratios at 40,000 presentations.
CONDITION_PRESENTATION_BUDGET = {
    "real_only":              (40000, 0),
    "real_classical":         (20000, 20000),
    "synth_0.5x_lambda_0.05": (26667, 13333),
    "synth_1.0x_lambda_0.05": (20000, 20000),
    "synth_0.5x_lambda_0.00": (26667, 13333),
    "synth_1.0x_lambda_0.00": (20000, 20000),
}

CONDITION_NAMES = tuple(CONDITION_POOL_SPEC.keys())
PROTOCOL_SEEDS = (42, 43, 44)

from scripts.phase4.data.split_loader import get_split_patients

TRAIN_PATIENTS = set(get_split_patients("train", required=True))
VAL_PATIENTS = set(get_split_patients("val", required=True))
TEST_PATIENTS = set(get_split_patients("test", required=True))

# ---------------------------------------------------------------------------
# PROTOCOL METRIC CONTRACT - order is fixed by the frozen protocol
# ---------------------------------------------------------------------------
PROTOCOL_METRIC_ORDER = [
    "mean_dice_macro",
    "per_class_dice_0_air",
    "per_class_dice_1_low_atten",
    "per_class_dice_2_soft_tissue",
    "per_class_dice_3_bone",
    "mean_iou_macro",
    "per_class_iou_0_air",
    "per_class_iou_1_low_atten",
    "per_class_iou_2_soft_tissue",
    "per_class_iou_3_bone",
    "pixel_accuracy",
]
PER_CLASS_DICE_KEYS = PROTOCOL_METRIC_ORDER[1:5]
PER_CLASS_IOU_KEYS = PROTOCOL_METRIC_ORDER[6:10]
CHECKPOINT_SELECTION_METRIC = "mean_dice_macro"
CHECKPOINT_SELECTION_DIRECTION = "maximize"
CHECKPOINT_SELECTION_TIE_BREAK = "earliest_step_wins"

# ---------------------------------------------------------------------------
# IMPLEMENTATION DEFAULTS for protocol-silent items (reported as gaps)
# ---------------------------------------------------------------------------
IMPLEMENTATION_DEFAULTS = {
    "validation_interval_steps": 500,
    "checkpoint_selection_metric": CHECKPOINT_SELECTION_METRIC,
    "checkpoint_selection_direction": CHECKPOINT_SELECTION_DIRECTION,
    "checkpoint_selection_tie_break": CHECKPOINT_SELECTION_TIE_BREAK,
    "lr_schedule": "constant",
    "gradient_clipping": "none",
    "adamw_betas": "pytorch default (0.900, 0.999)",
    "adamw_eps": "pytorch default (1e-08)",
    "precision": "float32",
    "device_policy": "cuda:0 if available else cpu",
    "resume_policy": "deterministic schedule replay from recorded optimizer step",
    "bootstrap_replicates": 1000,
    "bootstrap_confidence_level": 0.95,
    "bootstrap_unit": "patient cluster (N=5), not slice",
}


class ProtocolError(RuntimeError):
    """Code and the frozen protocol disagree, or the protocol is absent."""


class TrainingError(RuntimeError):
    """A run cannot be completed correctly."""


class TestPartitionViolation(RuntimeError):
    """Any attempt to load a held-out test patient."""


# ---------------------------------------------------------------------------
# CONSOLE
# ---------------------------------------------------------------------------
def configure_console() -> None:
    """Make stdout/stderr safe on a default cp1252 Windows console.

    All status text in this module is ASCII-only. This additionally forces
    UTF-8 with errors='replace' where the stream supports it, so any future
    non-ASCII character degrades to '?' instead of raising.
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def say(message: str = "") -> None:
    """Print a line guaranteed to survive a cp1252 console."""
    text = str(message)
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))

# ---------------------------------------------------------------------------
# HASHING, TIME, AND FROZEN-PROTOCOL ACCESS
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_if_exists(path: str) -> Optional[str]:
    return sha256_file(path) if path and os.path.isfile(path) else None


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_protocol(
    path: str = PROTOCOL_PATH,
    expected_sha256: Optional[str] = PROTOCOL_SHA256,
) -> Dict[str, Any]:
    """Load the frozen protocol, refusing to continue if its hash changed."""
    if not os.path.isfile(path):
        raise ProtocolError("Frozen protocol not found: %s" % path)
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ProtocolError(
            "Frozen protocol SHA-256 mismatch.\n"
            "  path:     %s\n  expected: %s\n  actual:   %s\n"
            "The executor refuses to train against an unrecognised protocol. "
            "If the amendment is intentional, update PROTOCOL_SHA256 and re-run "
            "the Phase 4.8.9 verification suite."
            % (path, expected_sha256, actual)
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolError(message)


def resolve_downstream_config(protocol: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and validate every downstream training parameter from the protocol."""
    _require(protocol.get("protocol_version") == PROTOCOL_VERSION,
             "Protocol version is %r but the executor implements %r"
             % (protocol.get("protocol_version"), PROTOCOL_VERSION))
    _require("downstream_augmentation_matrix" in protocol,
             "Protocol has no downstream_augmentation_matrix block")
    matrix = protocol["downstream_augmentation_matrix"]

    required = (
        "architecture", "trainable_parameters", "optimizer_steps_per_run",
        "batch_size", "optimizer", "learning_rate", "weight_decay",
        "loss_function", "total_runs", "conditions", "evaluation_metrics",
        "evaluation_target", "results_reporting",
    )
    for key in required:
        _require(key in matrix,
                 "Protocol downstream_augmentation_matrix is missing '%s'" % key)

    _require(matrix["architecture"] == "DownstreamSegmentationUNet",
             "Protocol architecture is '%s'; the executor implements "
             "DownstreamSegmentationUNet" % matrix["architecture"])
    _require(str(matrix["optimizer"]).upper() == "ADAMW",
             "Protocol optimizer is '%s'; the executor implements AdamW"
             % matrix["optimizer"])
    _require(str(matrix["loss_function"]).startswith("Combined Dice + Cross-Entropy"),
             "Protocol loss_function is '%s'; the executor implements "
             "'Combined Dice + Cross-Entropy'" % matrix["loss_function"])

    steps = int(matrix["optimizer_steps_per_run"])
    batch = int(matrix["batch_size"])
    total_presentations = steps * batch
    _require(total_presentations == 40000,
             "Protocol steps x batch = %d x %d = %d presentations; expected 40,000"
             % (steps, batch, total_presentations))

    metrics = list(matrix["evaluation_metrics"])
    _require(metrics == PROTOCOL_METRIC_ORDER,
             "Protocol evaluation_metrics does not match the executor metric "
             "contract.\n  protocol: %s\n  executor: %s"
             % (metrics, PROTOCOL_METRIC_ORDER))

    # Checkpoint-selection contract (protocol v1.4.1-amended). Direction is
    # maximisation because mean_dice_macro grows with segmentation overlap, and
    # ties retain the earlier step so selection is deterministic.
    selection = matrix.get("checkpoint_selection")
    _require(isinstance(selection, dict),
             "Protocol downstream_augmentation_matrix is missing the "
             "checkpoint_selection block")
    _require(selection.get("metric") == CHECKPOINT_SELECTION_METRIC,
             "Protocol checkpoint_selection.metric is %r but the executor "
             "selects on %r" % (selection.get("metric"), CHECKPOINT_SELECTION_METRIC))
    _require(selection.get("direction") == CHECKPOINT_SELECTION_DIRECTION,
             "Protocol checkpoint_selection.direction is %r but the executor "
             "implements %r" % (selection.get("direction"),
                                CHECKPOINT_SELECTION_DIRECTION))
    _require(selection.get("scope") == "per_run",
             "Protocol checkpoint_selection.scope is %r; the executor selects "
             "independently per condition x seed run" % selection.get("scope"))
    _require(str(selection.get("evaluation_data", "")).startswith(
                 "REAL_VALIDATION_IMAGES_ONLY"),
             "Protocol checkpoint_selection.evaluation_data is %r; the executor "
             "selects on the real-only validation cohort"
             % selection.get("evaluation_data"))
    tie_break = selection.get("tie_break") or {}
    _require(tie_break.get("rule") == CHECKPOINT_SELECTION_TIE_BREAK,
             "Protocol checkpoint_selection.tie_break.rule is %r but the "
             "executor implements %r"
             % (tie_break.get("rule"), CHECKPOINT_SELECTION_TIE_BREAK))

    conditions = {entry["name"]: entry for entry in matrix["conditions"]}
    _require(set(conditions) == set(CONDITION_NAMES),
             "Protocol conditions %s do not match executor conditions %s"
             % (sorted(conditions), sorted(CONDITION_NAMES)))
    _require(int(matrix["total_runs"]) == len(conditions) * len(PROTOCOL_SEEDS),
             "Protocol total_runs (%s) != conditions (%d) x seeds (%d)"
             % (matrix["total_runs"], len(conditions), len(PROTOCOL_SEEDS)))
    for name, entry in conditions.items():
        _require(tuple(entry["seeds"]) == PROTOCOL_SEEDS,
                 "Condition %s seeds %s do not match %s"
                 % (name, entry["seeds"], list(PROTOCOL_SEEDS)))

    # COND_2 classical denoiser parameters must match the frozen P1 NLM config.
    classical = conditions["real_classical"].get("classical_denoiser")
    _require(isinstance(classical, dict),
             "Protocol COND_2 is missing the classical_denoiser block")
    for key in ("patch_size", "patch_distance", "h_factor", "fast_mode"):
        _require(classical[key] == P1_NLM_CONFIG[key],
                 "Protocol COND_2 classical_denoiser.%s = %r but the executor "
                 "uses %r" % (key, classical[key], P1_NLM_CONFIG[key]))

    # The 0.5x subset rule identity must match.
    rule = matrix.get("synthetic_pool_subset_rule") or {}
    _require(rule.get("rule_id") == SYNTH_0_5X_SUBSET_RULE_ID,
             "Protocol synthetic_pool_subset_rule.rule_id = %r but the executor "
             "implements %r" % (rule.get("rule_id"), SYNTH_0_5X_SUBSET_RULE_ID))
    _require(int(rule.get("pool_size", -1)) == SYNTH_0_5X_POOL_SIZE,
             "Protocol subset pool_size = %r but the executor implements %d"
             % (rule.get("pool_size"), SYNTH_0_5X_POOL_SIZE))

    splits = protocol["authoritative_patient_splits"]
    for key, expected_set, count_key in (
        ("train_patient_ids", TRAIN_PATIENTS, "train_patient_count"),
        ("validation_patient_ids", VAL_PATIENTS, "validation_patient_count"),
        ("test_patient_ids", TEST_PATIENTS, "test_patient_count"),
    ):
        proto_ids = [x for x in splits.get(key, []) if x and x != "<REDACTED_PATIENT_ID>"]
        if proto_ids:
            _require(set(proto_ids) == expected_set, f"Protocol {key} do not match local split")
        _require(count_key in splits, f"Protocol is missing required count key '{count_key}'")
        _require(len(expected_set) > 0, f"Local split for {key} is empty")
        _require(
            len(expected_set) == int(splits[count_key]),
            f"Local split count ({len(expected_set)}) does not match protocol {count_key} ({splits[count_key]})",
        )
    _require(not (TRAIN_PATIENTS & VAL_PATIENTS)
             and not (TRAIN_PATIENTS & TEST_PATIENTS)
             and not (VAL_PATIENTS & TEST_PATIENTS),
             "Patient partitions overlap")

    return {
        "architecture": matrix["architecture"],
        "trainable_parameters": int(matrix["trainable_parameters"]),
        "optimizer_steps_per_run": steps,
        "batch_size": batch,
        "total_presentations": total_presentations,
        "optimizer": str(matrix["optimizer"]),
        "learning_rate": float(matrix["learning_rate"]),
        "weight_decay": float(matrix["weight_decay"]),
        "loss_function": str(matrix["loss_function"]),
        "total_runs": int(matrix["total_runs"]),
        "conditions": conditions,
        "evaluation_metrics": metrics,
        "checkpoint_selection": selection,
        "evaluation_target": matrix["evaluation_target"],
        "results_reporting": matrix["results_reporting"],
        "subset_rule": matrix.get("synthetic_pool_subset_rule"),
        "statistical": protocol["frozen_statistical_protocol"],
        "splits": splits,
        "manifests": protocol["authoritative_manifests"],
        "registry": protocol["frozen_model_registry"],
        "protocol_version": protocol["protocol_version"],
        "protocol_status": protocol.get("status"),
    }


def derive_presentation_budget(total_presentations: int, synthetic_ratio: float,
                               classical_ratio: float = 0.0) -> Tuple[int, int]:
    """Split a fixed presentation budget using the protocol's ratio semantics.

    A ratio r means the augmented stream carries r/(1+r) of all presentations,
    so the realised real:augmented presentation ratio equals r. Rounding is
    applied to the augmented side and the remainder goes to real, keeping the
    total exact.
    """
    ratio = max(float(synthetic_ratio), float(classical_ratio))
    if ratio <= 0.0:
        return int(total_presentations), 0
    augmented = int(round(float(total_presentations) * ratio / (1.0 + ratio)))
    augmented = max(0, min(int(total_presentations), augmented))
    return int(total_presentations) - augmented, augmented


def resolve_condition_plan(protocol_config: Dict[str, Any],
                           condition: str) -> Dict[str, Any]:
    """Resolve one condition's data sources, pool sizes and presentation budget."""
    if condition not in CONDITION_NAMES:
        raise ProtocolError("Unknown condition %r" % condition)
    entry = protocol_config["conditions"][condition]
    spec = CONDITION_POOL_SPEC[condition]

    synthetic_ratio = float(entry.get("synthetic_ratio", 0.0) or 0.0)
    classical_ratio = float(entry.get("classical_ratio", 0.0) or 0.0)
    target_real, target_aug = derive_presentation_budget(
        protocol_config["total_presentations"], synthetic_ratio, classical_ratio)

    expected = CONDITION_PRESENTATION_BUDGET[condition]
    if (target_real, target_aug) != expected:
        raise ProtocolError(
            "Derived presentation budget for %s is (%d, %d) but the frozen "
            "cross-check expects (%d, %d)"
            % (condition, target_real, target_aug, expected[0], expected[1]))

    declared_total = entry.get("total_items_per_epoch")
    if declared_total is not None and int(declared_total) != spec["total"]:
        raise ProtocolError(
            "Protocol total_items_per_epoch for %s is %s but the executor "
            "builds %d items" % (condition, declared_total, spec["total"]))

    pool_kind = "real"
    if condition == "real_classical":
        pool_kind = "P1_NLM"
    elif synthetic_ratio > 0.0:
        pool_kind = "synthetic"

    return {
        "condition": condition,
        "condition_id": spec["cond_id"],
        "synthetic_ratio": synthetic_ratio,
        "classical_ratio": classical_ratio,
        "target_real": int(target_real),
        "target_aug": int(target_aug),
        "expected_real_pool": int(spec["real"]),
        "expected_aug_pool": int(spec["aug"]),
        "expected_total_pool": int(spec["total"]),
        "pool_kind": pool_kind,
        "generator_checkpoint": entry.get("generator_checkpoint"),
        "generator_sha256": entry.get("generator_sha256"),
        "synthetic_pool_size": entry.get("synthetic_pool_size"),
        "synthetic_subset_rule_id": entry.get("synthetic_subset_rule_id"),
    }


# ---------------------------------------------------------------------------
# DETERMINISM
# ---------------------------------------------------------------------------
def set_seeds(seed: int) -> None:
    """Seed every RNG this executor touches.

    Mirrors scripts/phase4/training/train_baseline_p2.py::set_seeds and extends
    it to the stdlib random module, which the parent module left implicit.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker deterministically from the loader generator."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


# ---------------------------------------------------------------------------
# THRESHOLD-DERIVED LABEL EXTRACTION (from the full-dose reference)
# ---------------------------------------------------------------------------
def derive_compartment_labels(full_dose_norm: torch.Tensor) -> torch.Tensor:
    """Derive 4-class labels from a normalized full-dose CT slice [-1, 1].

      Class 0 Air / Background        HU <= -900
      Class 1 Low-Attenuation / Lung  -900 < HU <= -200
      Class 2 Soft Tissue             -200 < HU <=  200
      Class 3 Bone / High-Attenuation HU >  200

    Returns a LongTensor of shape (H, W) with class indices [0, 1, 2, 3].
    """
    hu = norm_to_hu(full_dose_norm.detach().cpu())
    if hu.ndim == 3 and hu.shape[0] == 1:
        hu = hu.squeeze(0)

    labels = torch.zeros_like(hu, dtype=torch.long)
    labels[(hu > -900.0) & (hu <= -200.0)] = 1
    labels[(hu > -200.0) & (hu <= 200.0)] = 2
    labels[hu > 200.0] = 3
    return labels


LABEL_DERIVATION = (
    "derive_compartment_labels(full_dose); thresholds Air<=-900, "
    "Low(-900,-200], Soft(-200,200], Bone>200"
)


# ---------------------------------------------------------------------------
# DOWNSTREAM SEGMENTATION ARCHITECTURE
# ---------------------------------------------------------------------------
class DownstreamSegmentationUNet(nn.Module):
    """Lightweight 4-class segmentation U-Net adapted from the LightweightUNet backbone.

    Input:  (B, 1, H, W) normalized CT slice.
    Output: (B, 4, H, W) class logits.
    Trainable parameters: exactly 1,733,732.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 4,
                 base_channels: int = 32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
        )
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 8, 3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 8, base_channels * 8, 3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(base_channels * 8, base_channels * 4, 3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
        )

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Conv2d(base_channels, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.classifier(d1)


MODEL_ARCHITECTURE = "DownstreamSegmentationUNet"
MODEL_CONFIG = {
    "in_channels": 1,
    "num_classes": 4,
    "base_channels": 32,
}

# Native-resolution body patch used for every training sample (protocol preprocessing).
TRAIN_PATCH_SIZE = 128


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_downstream_model(expected_parameters: int,
                           device: torch.device) -> nn.Module:
    """Instantiate the downstream U-Net and assert the protocol parameter count."""
    model = DownstreamSegmentationUNet(**MODEL_CONFIG).to(device)
    actual = count_trainable_parameters(model)
    if actual != expected_parameters:
        raise ProtocolError(
            "Downstream model has %s trainable parameters; the frozen protocol "
            "declares %s" % (format(actual, ","), format(expected_parameters, ",")))
    return model


# ---------------------------------------------------------------------------
# LOSS FUNCTION: COMBINED DICE + CROSS-ENTROPY (equal weighting)
# ---------------------------------------------------------------------------
class CombinedDiceCELoss(nn.Module):
    """ce_loss + dice_loss, matching the protocol's 'equal weighting' wording."""

    def __init__(self, num_classes: int = 4, smooth: float = 1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        probs = F.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_onehot, dim=dims)
        cardinality = torch.sum(probs + targets_onehot, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - torch.mean(dice_per_class)
        return ce_loss + dice_loss


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------
def compute_multiclass_metrics(preds: torch.Tensor, targets: torch.Tensor,
                               num_classes: int = 4) -> dict:
    """Per-batch Dice/IoU/accuracy, kept for single-batch diagnostics."""
    metrics = {}
    for c in range(num_classes):
        p_c = (preds == c).float()
        t_c = (targets == c).float()
        inter = (p_c * t_c).sum().item()
        total = p_c.sum().item() + t_c.sum().item()
        union = total - inter
        if total == 0:
            d_c = 1.0
            iou_c = 1.0
        else:
            d_c = (2.0 * inter) / total
            iou_c = inter / union if union > 0 else 1.0
        metrics["dice_class_%d" % c] = d_c
        metrics["iou_class_%d" % c] = iou_c
    metrics["mean_dice"] = float(np.mean([metrics["dice_class_%d" % c]
                                          for c in range(num_classes)]))
    metrics["mean_iou"] = float(np.mean([metrics["iou_class_%d" % c]
                                         for c in range(num_classes)]))
    metrics["pixel_accuracy"] = (preds == targets).float().mean().item()
    return metrics


def confusion_matrix_2d(preds: torch.Tensor, targets: torch.Tensor,
                        num_classes: int = 4) -> np.ndarray:
    """Confusion matrix with rows = reference class, columns = predicted class."""
    p = preds.detach().to(torch.int64).reshape(-1).cpu().numpy()
    t = targets.detach().to(torch.int64).reshape(-1).cpu().numpy()
    flat = np.bincount(t * num_classes + p, minlength=num_classes * num_classes)
    return flat.reshape(num_classes, num_classes).astype(np.float64)


def metrics_from_confusion(cm: np.ndarray, num_classes: int = 4) -> Dict[str, float]:
    """Protocol-named metrics computed from a pooled confusion matrix.

    Dice per class = 2*TP / (predicted positives + reference positives).
    IoU per class  = TP / (predicted positives + reference positives - TP).
    A class with no reference and no predicted pixels in the evaluated cohort
    scores 1.0, matching the convention already used in this project.
    """
    cm = np.asarray(cm, dtype=np.float64)
    inter = np.diag(cm).copy()
    row = cm.sum(axis=1)
    col = cm.sum(axis=0)
    card = row + col
    union = card - inter

    dice = np.ones(num_classes, dtype=np.float64)
    iou = np.ones(num_classes, dtype=np.float64)
    for c in range(num_classes):
        if card[c] > 0:
            dice[c] = 2.0 * inter[c] / card[c]
            iou[c] = (inter[c] / union[c]) if union[c] > 0 else 1.0
        else:
            dice[c] = 1.0
            iou[c] = 1.0

    total = float(cm.sum())
    correct = float(np.trace(cm))
    accuracy = (correct / total) if total > 0 else 0.0

    values = {
        "mean_dice_macro": float(np.mean(dice)),
        "per_class_dice_0_air": float(dice[0]),
        "per_class_dice_1_low_atten": float(dice[1]),
        "per_class_dice_2_soft_tissue": float(dice[2]),
        "per_class_dice_3_bone": float(dice[3]),
        "mean_iou_macro": float(np.mean(iou)),
        "per_class_iou_0_air": float(iou[0]),
        "per_class_iou_1_low_atten": float(iou[1]),
        "per_class_iou_2_soft_tissue": float(iou[2]),
        "per_class_iou_3_bone": float(iou[3]),
        "pixel_accuracy": float(accuracy),
    }
    return {key: values[key] for key in PROTOCOL_METRIC_ORDER}


def patient_clustered_bootstrap(values: Sequence[float], replicates: int = 1000,
                                level: float = 0.95,
                                seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval over PATIENT clusters.

    The resampling unit is the patient, not the slice. With N=5 validation
    patients the interval is necessarily wide; that width is the honest
    statement of what five clusters can support.
    """
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1 or replicates <= 0:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, arr.size, size=(int(replicates), arr.size))
    means = arr[draws].mean(axis=1)
    alpha = (1.0 - float(level)) / 2.0
    lo, hi = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return (float(lo), float(hi))


@dataclass
class ValidationResult:
    """Metrics for one pass over the real-only validation cohort."""

    step: int
    n_samples: int
    n_patients: int
    metrics: Dict[str, float]
    per_patient: Dict[str, Dict[str, float]]
    patient_mean: Dict[str, float]
    patient_std: Dict[str, float]
    bootstrap_ci: Dict[str, Tuple[float, float]]
    val_loss: Optional[float] = None

    def to_row(self) -> Dict[str, Any]:
        row = {
            "optimizer_step": int(self.step),
            "n_samples": int(self.n_samples),
            "n_patients": int(self.n_patients),
            "val_loss": self.val_loss,
        }
        row.update(self.metrics)
        row["patient_mean_dice_macro"] = self.patient_mean.get("mean_dice_macro")
        row["patient_std_dice_macro"] = self.patient_std.get("mean_dice_macro")
        row["patient_ci_low_dice_macro"] = self.bootstrap_ci.get(
            "mean_dice_macro", (None, None))[0]
        row["patient_ci_high_dice_macro"] = self.bootstrap_ci.get(
            "mean_dice_macro", (None, None))[1]
        row["patient_mean_iou_macro"] = self.patient_mean.get("mean_iou_macro")
        row["patient_std_iou_macro"] = self.patient_std.get("mean_iou_macro")
        return row

    def to_json(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "n_samples": int(self.n_samples),
            "n_patients": int(self.n_patients),
            "val_loss": self.val_loss,
            "metrics": dict(self.metrics),
            "per_patient": {k: dict(v) for k, v in self.per_patient.items()},
            "patient_mean": dict(self.patient_mean),
            "patient_std": dict(self.patient_std),
            "bootstrap_ci": {k: list(v) for k, v in self.bootstrap_ci.items()},
            "bootstrap_unit": IMPLEMENTATION_DEFAULTS["bootstrap_unit"],
        }


def validate_downstream(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    step: int = 0,
    num_classes: int = 4,
    criterion: Optional[nn.Module] = None,
    patient_whitelist: Optional[set] = None,
    bootstrap_replicates: int = 1000,
    bootstrap_level: float = 0.95,
    bootstrap_seed: int = 0,
    max_batches: Optional[int] = None,
) -> ValidationResult:
    """Evaluate the model on real-only validation data.

    Every sample is checked against the held-out test partition before it is
    used, so a mis-wired loader aborts the run instead of silently reporting a
    contaminated metric.
    """
    was_training = model.training
    model.eval()

    per_patient_cm: Dict[str, np.ndarray] = {}
    loss_total = 0.0
    loss_batches = 0
    n_samples = 0

    try:
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                if max_batches is not None and batch_index >= max_batches:
                    break
                patient_ids = batch["patient_id"]
                if isinstance(patient_ids, str):
                    patient_ids = [patient_ids]

                for pid in patient_ids:
                    pid = str(pid)
                    if pid in TEST_PATIENTS:
                        raise TestPartitionViolation(
                            "Validation request for held-out test patient %s "
                            "was blocked" % pid)
                    if patient_whitelist is not None and pid not in patient_whitelist:
                        raise TestPartitionViolation(
                            "Validation patient %s is outside the frozen "
                            "validation cohort %s"
                            % (pid, sorted(patient_whitelist)))

                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                if images.ndim != 4 or labels.ndim != 3:
                    raise TrainingError(
                        "Validation batch has unexpected shapes image=%s label=%s"
                        % (tuple(images.shape), tuple(labels.shape)))

                logits = model(images)
                if criterion is not None:
                    loss_total += float(criterion(logits, labels).item())
                    loss_batches += 1

                preds = torch.argmax(logits, dim=1)
                for i in range(images.shape[0]):
                    pid = str(patient_ids[i])
                    cm = confusion_matrix_2d(preds[i], labels[i], num_classes)
                    per_patient_cm[pid] = per_patient_cm.get(pid, 0.0) + cm
                    n_samples += 1
    finally:
        model.train(was_training)

    if n_samples == 0:
        raise TrainingError("Validation produced zero samples")

    cohort_cm = np.zeros((num_classes, num_classes), dtype=np.float64)
    for cm in per_patient_cm.values():
        cohort_cm += cm

    metrics = metrics_from_confusion(cohort_cm, num_classes)

    # Protocol v1.4.1-amended invalid_metric_handling: a pass that is missing a
    # protocol metric, or yields a non-finite value for one, is a hard run
    # failure. It is never eligible for checkpoint selection.
    missing_metrics = [key for key in PROTOCOL_METRIC_ORDER if key not in metrics]
    if missing_metrics:
        raise TrainingError(
            "Validation at step %d is missing protocol metrics: %s"
            % (int(step), missing_metrics))
    non_finite_metrics = [
        key for key in PROTOCOL_METRIC_ORDER
        if not np.isfinite(float(metrics[key]))]
    if non_finite_metrics:
        raise TrainingError(
            "Validation at step %d produced non-finite protocol metrics: %s"
            % (int(step), non_finite_metrics))

    per_patient = {pid: metrics_from_confusion(cm, num_classes)
                   for pid, cm in sorted(per_patient_cm.items())}

    patient_mean: Dict[str, float] = {}
    patient_std: Dict[str, float] = {}
    for key in PROTOCOL_METRIC_ORDER:
        series = np.asarray([per_patient[pid][key] for pid in sorted(per_patient)],
                            dtype=np.float64)
        patient_mean[key] = float(series.mean()) if series.size else float("nan")
        patient_std[key] = (float(series.std(ddof=1)) if series.size > 1
                            else 0.0)

    bootstrap_ci: Dict[str, Tuple[float, float]] = {}
    for key in PROTOCOL_METRIC_ORDER:
        series = [per_patient[pid][key] for pid in sorted(per_patient)]
        bootstrap_ci[key] = patient_clustered_bootstrap(
            series, replicates=bootstrap_replicates, level=bootstrap_level,
            seed=bootstrap_seed)

    return ValidationResult(
        step=int(step),
        n_samples=int(n_samples),
        n_patients=len(per_patient),
        metrics=metrics,
        per_patient=per_patient,
        patient_mean=patient_mean,
        patient_std=patient_std,
        bootstrap_ci=bootstrap_ci,
        val_loss=(loss_total / loss_batches) if loss_batches else None,
    )


# ---------------------------------------------------------------------------
# DATASET WRAPPERS
# ---------------------------------------------------------------------------
def assert_not_test_patient(patient_id: Any, where: str) -> None:
    """Hard guard: no code path may materialize a held-out test patient."""
    if str(patient_id) in TEST_PATIENTS:
        raise TestPartitionViolation(
            "%s requested held-out test patient %s; test access is forbidden"
            % (where, patient_id))


class RealDownstreamDataset(Dataset):
    """Real degraded CT patches labelled from the full-dose reference.

    A native-resolution body patch is cut at the same coordinates in the
    degraded input and the full-dose reference, so image and label are always
    spatially identical.
    """

    def __init__(self, base_ds: MultiDoseCTDataset,
                 patch_size: int = TRAIN_PATCH_SIZE, seed: int = 42):
        self.base_ds = base_ds
        self.patch_size = int(patch_size)
        self.rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.base_ds[idx]
        assert_not_test_patient(item["patient_id"], "RealDownstreamDataset")
        full_patch, image_patch = extract_body_patch(
            item["full"].float(), item["noisy"].float(),
            self.patch_size, 0.35, self.rng)
        return {
            "sample_id": item["sample_id"],
            "patient_id": item["patient_id"],
            "image": image_patch,
            "label": derive_compartment_labels(full_patch),
            "is_augmented": False,
            "is_synthetic": False,
            "is_nlm_denoised": False,
        }


class ValidationDownstreamDataset(Dataset):
    """Full-resolution real-only validation samples.

    No patch sampling and no augmentation: metrics are computed over the whole
    512x512 slice with labels derived from the unmodified full-dose reference.
    """

    def __init__(self, base_ds: MultiDoseCTDataset):
        self.base_ds = base_ds

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.base_ds[idx]
        assert_not_test_patient(item["patient_id"], "ValidationDownstreamDataset")
        return {
            "sample_id": item["sample_id"],
            "patient_id": item["patient_id"],
            "image": item["noisy"].float(),
            "label": derive_compartment_labels(item["full"]),
            "is_augmented": False,
            "is_synthetic": False,
            "is_nlm_denoised": False,
        }


class SyntheticDownstreamDataset(Dataset):
    """Pre-generated synthetic restorations paired with full-dose-derived labels.

    subset_indices restricts the nominal pool to specific base-dataset indices,
    which is how the protocol's 390-identity 0.5x pool is realised.

    A missing synthetic file is a hard error. Substituting the degraded input
    would silently change the declared pool composition.
    """

    def __init__(self, synth_dir: str, base_ds: MultiDoseCTDataset,
                 subset_indices: Optional[Sequence[int]] = None,
                 condition_id: str = "",
                 patch_size: int = TRAIN_PATCH_SIZE, seed: int = 42):
        if not synth_dir:
            raise ValueError(
                "SyntheticDownstreamDataset requires a synth_dir; refusing to "
                "fall back to real low-dose inputs")
        self.synth_dir = synth_dir
        self.base_ds = base_ds
        self.condition_id = condition_id
        self.patch_size = int(patch_size)
        self.rng = np.random.default_rng(int(seed))
        if subset_indices is None:
            self.subset_indices = list(range(len(base_ds)))
        else:
            self.subset_indices = [int(i) for i in subset_indices]

    def __len__(self) -> int:
        return len(self.subset_indices)

    def synthetic_path(self, base_idx: int) -> str:
        sample_id = self.base_ds[int(base_idx)]["sample_id"]
        return os.path.join(self.synth_dir, "%s.pt" % sample_id)

    def missing_files(self) -> List[str]:
        return [p for p in (self.synthetic_path(i) for i in self.subset_indices)
                if not os.path.isfile(p)]

    def __getitem__(self, i: int) -> dict:
        base_idx = int(self.subset_indices[i])
        item = self.base_ds[base_idx]
        assert_not_test_patient(item["patient_id"], "SyntheticDownstreamDataset")
        sample_id = item["sample_id"]

        synth_file = os.path.join(self.synth_dir, "%s.pt" % sample_id)
        if not os.path.isfile(synth_file):
            raise FileNotFoundError(
                "[%s] Missing synthetic file for '%s': %s. Training is aborted: "
                "substituting the degraded input would change the declared "
                "condition pool."
                % (self.condition_id or "synthetic", sample_id, synth_file))

        payload = torch.load(synth_file, map_location="cpu", weights_only=False)
        if "restored_normalized" not in payload:
            raise TrainingError(
                "Synthetic file %s has no 'restored_normalized' key" % synth_file)
        image = payload["restored_normalized"].float()
        if image.ndim == 2:
            image = image.unsqueeze(0)

        reference = item["full"].float()
        if tuple(image.shape[-2:]) != tuple(reference.shape[-2:]):
            raise TrainingError(
                "Synthetic file %s is %s but the full-dose reference slice is "
                "%s; the executor will not resize or crop a generated slice "
                "silently." % (synth_file, tuple(image.shape[-2:]),
                               tuple(reference.shape[-2:])))

        full_patch, image_patch = extract_body_patch(
            reference, image, self.patch_size, 0.35, self.rng)

        return {
            "sample_id": sample_id,
            "patient_id": item["patient_id"],
            "image": image_patch,
            "label": derive_compartment_labels(full_patch),
            "is_augmented": True,
            "is_synthetic": True,
            "is_nlm_denoised": False,
        }


class NLMDenoisedDownstreamDataset(Dataset):
    """COND_2 comparator: frozen P1 Non-Local Means on the degraded input only.

    No geometric transform is applied. The reference label always comes from
    the original unmodified full-dose slice, so the denoised image never
    defines its own target. NLM is deterministic and zero-parameter, so
    memoising by base index is exact rather than approximate.
    """

    def __init__(self, base_ds: MultiDoseCTDataset, cache_size: Optional[int] = None,
                 patch_size: int = TRAIN_PATCH_SIZE, seed: int = 42):
        self.base_ds = base_ds
        self.nlm = BaselineP1_NonLocalMeans(
            patch_size=P1_NLM_CONFIG["patch_size"],
            patch_distance=P1_NLM_CONFIG["patch_distance"],
            h_factor=P1_NLM_CONFIG["h_factor"],
        )
        self.patch_size = int(patch_size)
        self.rng = np.random.default_rng(int(seed))
        # A patch is sampled afresh on every visit, so a base-index keyed cache
        # would return the denoising of a different crop. NLM is deterministic
        # and zero-parameter, so it is recomputed instead.
        self._cache: Dict[int, torch.Tensor] = {}
        self._cache_size = 0 if cache_size is None else int(cache_size)
        self.nlm_computations = 0
        self.cache_hits = 0

    def __len__(self) -> int:
        return len(self.base_ds)

    def _denoise(self, base_idx: int, noisy: torch.Tensor) -> torch.Tensor:
        cached = self._cache.get(base_idx)
        if cached is not None:
            self.cache_hits += 1
            return cached
        restored = self.nlm.denoise_slice(noisy.squeeze(0).numpy())
        tensor = torch.from_numpy(np.ascontiguousarray(restored)).float().unsqueeze(0)
        self.nlm_computations += 1
        if len(self._cache) < self._cache_size:
            self._cache[base_idx] = tensor
        return tensor

    def __getitem__(self, base_idx: int) -> dict:
        item = self.base_ds[int(base_idx)]
        assert_not_test_patient(item["patient_id"], "NLMDenoisedDownstreamDataset")
        full_patch, noisy_patch = extract_body_patch(
            item["full"].float(), item["noisy"].float(),
            self.patch_size, 0.35, self.rng)
        return {
            "sample_id": item["sample_id"],
            "patient_id": item["patient_id"],
            "image": self._denoise(int(base_idx), noisy_patch),
            "label": derive_compartment_labels(full_patch),
            "is_augmented": True,
            "is_synthetic": False,
            "is_nlm_denoised": True,
        }


def select_0_5x_synthetic_subset(base_ds: MultiDoseCTDataset) -> list:
    """Deterministic, patient- and dose-balanced selection of the 390 identities.

    Rule 'balanced_even_slice_v1':
      1. Group the 780 training samples by source patient (39 groups).
      2. Within each patient, take the unique slice indices in ascending numeric
         order (10 per patient) and keep those at even positions (0, 2, 4, 6, 8),
         i.e. 5 slices per patient.
      3. Retain every dose condition for the kept slices (2 per slice), giving
         10 samples per patient and 390 identities in total.
      4. Emit base-dataset indices in ascending order.

    The rule depends only on patient id, slice index and dose label. It does
    not depend on the generator variant, on any random seed, or on any
    restoration-quality / downstream-performance measurement.
    """
    groups: Dict[str, List[Tuple[int, int]]] = {}
    records = base_ds.records
    for idx in range(len(records)):
        row = records.iloc[idx]
        sample_id = str(row["sample_id"])
        slice_idx = int(sample_id.split("_sl")[1].split("_")[0])
        groups.setdefault(str(row["patient_id"]), []).append((idx, slice_idx))

    selected: List[int] = []
    for pid in sorted(groups):
        slice_ids = sorted({s for _, s in groups[pid]})
        keep = set(slice_ids[0::2])
        for idx, slice_idx in groups[pid]:
            if slice_idx in keep:
                selected.append(idx)

    selected.sort()

    if len(selected) != SYNTH_0_5X_POOL_SIZE:
        raise RuntimeError(
            "0.5x subset rule '%s' produced %d identities; expected exactly %d"
            % (SYNTH_0_5X_SUBSET_RULE_ID, len(selected), SYNTH_0_5X_POOL_SIZE))
    return selected


# ---------------------------------------------------------------------------
# EXACT PRESENTATION-BUDGET SAMPLER
# ---------------------------------------------------------------------------
def build_exact_schedule(n_real_pool: int, n_aug_pool: int, target_real: int,
                         target_aug: int, seed: int,
                         total_presentations: int = 40000) -> List[int]:
    """Deterministic presentation schedule of exactly target_real + target_aug entries.

    Real indices occupy [0, n_real_pool); augmented indices occupy
    [n_real_pool, n_real_pool + n_aug_pool). Each stream is drawn as shuffled
    full epochs, truncated to the exact target, then the union is shuffled.
    """
    if target_real + target_aug != total_presentations:
        raise TrainingError(
            "Sampler targets %d + %d = %d presentations; the protocol requires "
            "exactly %d" % (target_real, target_aug,
                            target_real + target_aug, total_presentations))
    if target_real > 0 and n_real_pool <= 0:
        raise TrainingError("target_real > 0 but the real pool is empty")
    if target_aug > 0 and n_aug_pool <= 0:
        raise TrainingError("target_aug > 0 but the augmented pool is empty")

    rng = np.random.default_rng(int(seed))

    real_indices: List[int] = []
    while len(real_indices) < target_real:
        real_indices.extend(rng.permutation(n_real_pool).tolist())
    real_indices = real_indices[:target_real]

    aug_indices: List[int] = []
    if target_aug > 0:
        while len(aug_indices) < target_aug:
            aug_indices.extend(
                (n_real_pool + rng.permutation(n_aug_pool)).tolist())
        aug_indices = aug_indices[:target_aug]

    combined = np.array(real_indices + aug_indices, dtype=np.int64)
    return rng.permutation(combined).astype(int).tolist()


class ExactBudgetSampler(Sampler):
    """Sampler guaranteeing an exact real/augmented presentation split."""

    def __init__(self, n_real_pool: int, n_aug_pool: int, target_real: int,
                 target_aug: int, seed: int = 42,
                 total_presentations: int = 40000):
        self.n_real_pool = int(n_real_pool)
        self.n_aug_pool = int(n_aug_pool)
        self.target_real = int(target_real)
        self.target_aug = int(target_aug)
        self.seed = int(seed)
        self.schedule = build_exact_schedule(
            self.n_real_pool, self.n_aug_pool, self.target_real,
            self.target_aug, self.seed, total_presentations)

    def __iter__(self):
        return iter(self.schedule)

    def __len__(self) -> int:
        return len(self.schedule)


class IndexScheduleSampler(Sampler):
    """Emit a pre-computed index list verbatim (used for deterministic resume)."""

    def __init__(self, indices: Sequence[int]):
        self.indices = [int(i) for i in indices]

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


# ---------------------------------------------------------------------------
# OUTPUT NAMESPACES AND PATHS
# ---------------------------------------------------------------------------
def run_namespace(condition: str, seed: int) -> str:
    return "%s_seed%d" % (condition, int(seed))


def all_run_namespaces() -> List[str]:
    """The 18 condition x seed namespaces, in protocol order."""
    return [run_namespace(c, s) for c in CONDITION_NAMES for s in PROTOCOL_SEEDS]


def assert_unique_namespaces(namespaces: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Prove the 18 namespaces are distinct, and that each is one condition/seed pair."""
    namespaces = list(all_run_namespaces() if namespaces is None
                      else namespaces)
    expected = len(CONDITION_NAMES) * len(PROTOCOL_SEEDS)
    if len(namespaces) != expected:
        raise TrainingError(
            "Expected %d run namespaces, got %d" % (expected, len(namespaces)))
    if len(set(namespaces)) != len(namespaces):
        duplicates = sorted({n for n in namespaces if namespaces.count(n) > 1})
        raise TrainingError("Duplicate run namespaces: %s" % duplicates)

    pairs = set()
    for name in namespaces:
        condition, _, seed_text = name.rpartition("_seed")
        if condition not in CONDITION_NAMES:
            raise TrainingError("Namespace %r has an unknown condition" % name)
        try:
            seed = int(seed_text)
        except ValueError:
            raise TrainingError("Namespace %r has a non-integer seed" % name)
        if seed not in PROTOCOL_SEEDS:
            raise TrainingError("Namespace %r has an unregistered seed %s"
                                % (name, seed))
        pairs.add((condition, seed))
    if len(pairs) != expected:
        raise TrainingError("Namespace set does not cover the full condition x seed grid")
    return {"count": len(namespaces), "namespaces": namespaces}


def run_paths(condition: str, seed: int,
              log_root: str = LOG_ROOT, ckpt_root: str = CKPT_ROOT) -> Dict[str, str]:
    namespace = run_namespace(condition, seed)
    log_dir = os.path.join(log_root, namespace)
    ckpt_dir = os.path.join(ckpt_root, namespace)
    return {
        "namespace": namespace,
        "log_dir": log_dir,
        "ckpt_dir": ckpt_dir,
        "train_log": os.path.join(log_dir, "train_log.csv"),
        "val_log": os.path.join(log_dir, "val_log.csv"),
        "best_metrics": os.path.join(log_dir, "best_metrics.json"),
        "run_manifest": os.path.join(log_dir, "run_manifest.json"),
        "success_marker": os.path.join(log_dir, "RUN_SUCCESS.json"),
        "failure_marker": os.path.join(log_dir, "RUN_FAILED.json"),
        "best_checkpoint": os.path.join(ckpt_dir, "best_checkpoint.pt"),
        "final_checkpoint": os.path.join(ckpt_dir, "final_checkpoint.pt"),
        "latest_checkpoint": os.path.join(ckpt_dir, "latest_checkpoint.pt"),
    }


# ---------------------------------------------------------------------------
# SYNTHETIC DIRECTORY RESOLUTION (derived from the frozen augmentation manifest)
# ---------------------------------------------------------------------------
def resolve_synthetic_dirs(manifest_path: str = AUGMENTATION_MANIFEST_PATH) -> Dict[str, str]:
    """Map generator_variant -> on-disk directory, read from the frozen manifest."""
    if not os.path.isfile(manifest_path):
        raise TrainingError("Augmentation manifest not found: %s" % manifest_path)
    frame = pd.read_csv(manifest_path)
    if "generator_variant" not in frame.columns or "synthetic_output_path" not in frame.columns:
        raise TrainingError(
            "Augmentation manifest is missing generator_variant / "
            "synthetic_output_path columns")
    mapping: Dict[str, str] = {}
    for variant, group in frame.groupby("generator_variant"):
        dirs = {os.path.dirname(str(p).replace("\\", "/"))
                for p in group["synthetic_output_path"]}
        if len(dirs) != 1:
            raise TrainingError(
                "Generator variant %s maps to multiple directories: %s"
                % (variant, sorted(dirs)))
        mapping[str(variant)] = dirs.pop()
    return mapping


def generator_variant_for(plan: Dict[str, Any]) -> str:
    """Variant name is the checkpoint's parent directory, e.g. model_c_lambda_0.05."""
    checkpoint = plan.get("generator_checkpoint")
    if not checkpoint:
        raise TrainingError("Condition %s declares no generator checkpoint"
                            % plan["condition"])
    return os.path.basename(os.path.dirname(str(checkpoint).replace("\\", "/")))


# ---------------------------------------------------------------------------
# CONDITION-SPECIFIC TRAINING DATASET
# ---------------------------------------------------------------------------
def build_train_dataset(condition: str, plan: Dict[str, Any],
                        base_train_ds: MultiDoseCTDataset,
                        synthetic_dirs: Optional[Dict[str, str]] = None,
                        patch_size: int = TRAIN_PATCH_SIZE,
                        seed: int = 42) -> Dict[str, Any]:
    """Construct the condition's real + augmented pool and verify its composition.

    base_train_ds must yield full-resolution slices; every stream then cuts an
    aligned body patch of patch_size, so real, denoised and synthetic samples
    share one geometry and one label derivation.
    """
    real_ds = RealDownstreamDataset(base_train_ds, patch_size=patch_size, seed=seed)
    n_real = len(real_ds)
    augmented = None
    note = ""

    if condition == "real_only":
        dataset = real_ds
        n_aug = 0
        note = "real %d + 0" % n_real

    elif condition == "real_classical":
        augmented = NLMDenoisedDownstreamDataset(
            base_train_ds, patch_size=patch_size, seed=seed)
        dataset = ConcatDataset([real_ds, augmented])
        n_aug = len(augmented)
        note = "real %d + P1 NLM %d" % (n_real, n_aug)

    elif condition in ("synth_0.5x_lambda_0.05", "synth_0.5x_lambda_0.00"):
        variant = generator_variant_for(plan)
        synth_dir = (synthetic_dirs or {}).get(variant)
        if not synth_dir:
            raise TrainingError(
                "No synthetic directory resolved for generator variant %s; "
                "refusing to fall back to real low-dose inputs" % variant)
        subset = select_0_5x_synthetic_subset(base_train_ds)
        augmented = SyntheticDownstreamDataset(
            synth_dir, base_train_ds, subset_indices=subset,
            condition_id=condition, patch_size=patch_size, seed=seed)
        dataset = ConcatDataset([real_ds, augmented])
        n_aug = len(augmented)
        note = ("real %d + synthetic subset %d [%s]"
                % (n_real, n_aug, SYNTH_0_5X_SUBSET_RULE_ID))

    elif condition in ("synth_1.0x_lambda_0.05", "synth_1.0x_lambda_0.00"):
        variant = generator_variant_for(plan)
        synth_dir = (synthetic_dirs or {}).get(variant)
        if not synth_dir:
            raise TrainingError(
                "No synthetic directory resolved for generator variant %s; "
                "refusing to fall back to real low-dose inputs" % variant)
        augmented = SyntheticDownstreamDataset(
            synth_dir, base_train_ds, subset_indices=None,
            condition_id=condition, patch_size=patch_size, seed=seed)
        dataset = ConcatDataset([real_ds, augmented])
        n_aug = len(augmented)
        note = "real %d + synthetic %d" % (n_real, n_aug)

    else:
        raise TrainingError("Unhandled condition: %s" % condition)

    if (n_real, n_aug) != (plan["expected_real_pool"], plan["expected_aug_pool"]):
        raise TrainingError(
            "Pool composition mismatch for %s: implemented real=%d aug=%d; "
            "protocol requires real=%d aug=%d"
            % (condition, n_real, n_aug, plan["expected_real_pool"],
               plan["expected_aug_pool"]))
    if len(dataset) != plan["expected_total_pool"]:
        raise TrainingError(
            "Total pool size mismatch for %s: implemented %d; protocol requires %d"
            % (condition, len(dataset), plan["expected_total_pool"]))

    return {
        "dataset": dataset,
        "n_real_pool": int(n_real),
        "n_aug_pool": int(n_aug),
        "note": note,
        "augmented_dataset": augmented,
        "real_dataset": real_ds,
    }


def preflight_synthetic_files(plan: Dict[str, Any], built: Dict[str, Any]) -> int:
    """Stat every synthetic file the condition will sample. Returns the count checked."""
    augmented = built.get("augmented_dataset")
    if plan["pool_kind"] != "synthetic" or augmented is None:
        return 0
    missing = augmented.missing_files()
    if missing:
        raise TrainingError(
            "[%s] %d synthetic file(s) are missing; first is %s. Training is "
            "aborted rather than substituting real low-dose inputs."
            % (plan["condition"], len(missing), missing[0]))
    return len(augmented)


# ---------------------------------------------------------------------------
# REPRODUCIBILITY METADATA
# ---------------------------------------------------------------------------
def collect_input_hashes(plan: Dict[str, Any],
                         include_provenance: bool = True) -> Dict[str, Optional[str]]:
    hashes: Dict[str, Optional[str]] = {
        "protocol": sha256_if_exists(PROTOCOL_PATH),
        "dataset_manifest": sha256_if_exists(DATASET_MANIFEST_PATH),
        "patient_split": sha256_if_exists(PATIENT_SPLIT_PATH),
        "synthetic_augmentation_manifest": sha256_if_exists(AUGMENTATION_MANIFEST_PATH),
        "generator_checkpoint": None,
        "subset_manifest": None,
        "source_label_provenance": None,
    }
    if plan["pool_kind"] == "synthetic":
        hashes["generator_checkpoint"] = sha256_if_exists(
            str(plan["generator_checkpoint"]))
        if plan.get("synthetic_pool_size") == SYNTH_0_5X_POOL_SIZE:
            hashes["subset_manifest"] = sha256_if_exists(SUBSET_MANIFEST_PATH)
    if include_provenance:
        hashes["source_label_provenance"] = sha256_if_exists(PROVENANCE_PATH)
    return hashes


# ---------------------------------------------------------------------------
# CHECKPOINT AND JSON IO
# ---------------------------------------------------------------------------
def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = "%s.tmp" % path
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, default=_json_default)
        handle.write("\n")
    os.replace(tmp, path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError("Object of type %s is not JSON serializable" % type(value).__name__)


def save_checkpoint(path: str, *, model: nn.Module, optimizer: torch.optim.Optimizer,
                    condition: str, seed: int, step: int, presentations: int,
                    metrics: Optional[Dict[str, float]], protocol_sha256: str,
                    config: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> None:
    """Write a checkpoint atomically; a partial file is never left behind."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "condition": condition,
        "seed": int(seed),
        "optimizer_step": int(step),
        "presentations": int(presentations),
        "metrics": dict(metrics or {}),
        "protocol_sha256": protocol_sha256,
        "protocol_version": PROTOCOL_VERSION,
        "config": config,
        "saved_utc": utc_now(),
    }
    if extra:
        payload.update(extra)
    tmp = "%s.tmp" % path
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location: Any = "cpu") -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise TrainingError("Checkpoint not found: %s" % path)
    payload = torch.load(path, map_location=map_location, weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "optimizer_step"):
        if key not in payload:
            raise TrainingError("Checkpoint %s is missing '%s'" % (path, key))
    return payload


def verify_checkpoint_roundtrip(path: str, model: nn.Module,
                                expected_step: int) -> Dict[str, Any]:
    """Reload a checkpoint and confirm its contents match what was written."""
    payload = load_checkpoint(path)
    state = payload["model_state_dict"]
    model_keys = set(model.state_dict().keys())
    if set(state.keys()) != model_keys:
        raise TrainingError(
            "Checkpoint %s state_dict keys do not match the live model" % path)
    if int(payload["optimizer_step"]) != int(expected_step):
        raise TrainingError(
            "Checkpoint %s records step %s but %s was expected"
            % (path, payload["optimizer_step"], expected_step))
    return {
        "path": path,
        "sha256": sha256_file(path),
        "bytes": os.path.getsize(path),
        "optimizer_step": int(payload["optimizer_step"]),
        "tensors": len(state),
    }


# ---------------------------------------------------------------------------
# SMALL UTILITIES USED BY THE TRAINING LOOP
# ---------------------------------------------------------------------------
def param_signature(model: nn.Module) -> float:
    """Cheap scalar fingerprint used to prove that weights actually changed."""
    total = 0.0
    for param in model.parameters():
        total += float(param.detach().abs().sum().item())
    return total


def schedule_fingerprint(schedule: Sequence[int]) -> str:
    array = np.asarray(list(schedule), dtype=np.int32)
    return hashlib.sha256(array.tobytes()).hexdigest()


def system_info() -> Dict[str, Any]:
    import platform
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else None),
    }


def build_optimizer(model: nn.Module, protocol_config: Dict[str, Any]
                    ) -> torch.optim.Optimizer:
    """Protocol-declared AdamW. Betas/eps are PyTorch defaults (protocol gap)."""
    name = str(protocol_config["optimizer"]).upper()
    if name != "ADAMW":
        raise ProtocolError("Unsupported protocol optimizer %r" % protocol_config["optimizer"])
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(protocol_config["learning_rate"]),
        weight_decay=float(protocol_config["weight_decay"]),
    )


def optimizer_metadata(optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
    group = optimizer.param_groups[0]
    return {
        "name": type(optimizer).__name__,
        "learning_rate": float(group["lr"]),
        "weight_decay": float(group["weight_decay"]),
        "betas": list(group.get("betas", ())),
        "eps": float(group.get("eps", 0.0)),
        "schedule": IMPLEMENTATION_DEFAULTS["lr_schedule"],
        "gradient_clipping": IMPLEMENTATION_DEFAULTS["gradient_clipping"],
    }


# ---------------------------------------------------------------------------
# TRAINING RUN
# ---------------------------------------------------------------------------
def train_run(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    condition: str,
    seed: int,
    plan: Dict[str, Any],
    protocol_config: Dict[str, Any],
    protocol_sha256: str,
    schedule: Sequence[int],
    n_real_pool: int,
    val_patient_whitelist: Optional[set],
    log_dir: str,
    ckpt_dir: str,
    total_steps: int,
    batch_size: int,
    val_every: int,
    log_every: int,
    num_workers: int = 0,
    resume_from: Optional[str] = None,
    expected_val_samples: Optional[int] = None,
    expected_val_patients: Optional[int] = None,
    bootstrap_replicates: int = 1000,
    bootstrap_level: float = 0.95,
    run_metadata: Optional[Dict[str, Any]] = None,
    log_fn=say,
) -> Dict[str, Any]:
    """Run one condition/seed training job to completion and verify it.

    Every post-condition is checked before a success marker is written. A run
    that stops early, skips validation, or fails to persist checkpoints raises
    TrainingError and leaves no success marker.
    """
    device = next(model.parameters()).device
    # log_dir / ckpt_dir are namespace ROOTS; each run owns exactly one
    # subdirectory named after its condition and seed.
    paths = run_paths(condition, seed, log_dir or LOG_ROOT, ckpt_dir or CKPT_ROOT)
    log_dir = paths["log_dir"]
    ckpt_dir = paths["ckpt_dir"]
    for directory in (log_dir, ckpt_dir):
        # Output directories belong to the run, not to the logging callback:
        # a caller-supplied logger must not decide whether files can be written.
        os.makedirs(directory, exist_ok=True)

    if len(schedule) != total_steps * batch_size:
        raise TrainingError(
            "Schedule has %d entries; %d steps x batch %d requires %d"
            % (len(schedule), total_steps, batch_size, total_steps * batch_size))

    started_utc = utc_now()
    started_clock = time.time()

    start_step = 0
    if resume_from:
        payload = load_checkpoint(resume_from)
        if payload.get("condition") != condition or int(payload.get("seed", -1)) != int(seed):
            raise TrainingError(
                "Resume checkpoint belongs to %s/seed %s, not %s/seed %s"
                % (payload.get("condition"), payload.get("seed"), condition, seed))
        if payload.get("protocol_sha256") not in (None, protocol_sha256):
            raise TrainingError("Resume checkpoint was produced under a different protocol hash")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        start_step = int(payload["optimizer_step"])
        if start_step > total_steps:
            raise TrainingError(
                "Resume checkpoint records step %d beyond the %d-step budget"
                % (start_step, total_steps))
        log_fn("[resume] continuing from %s at optimizer step %d"
               % (resume_from, start_step))

    offset = start_step * batch_size
    remaining = list(schedule[offset:])
    if len(remaining) != (total_steps - start_step) * batch_size:
        raise TrainingError("Resume slice length is inconsistent with the budget")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=IndexScheduleSampler(remaining),
        drop_last=True,
        num_workers=int(num_workers),
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=make_loader_generator(seed),
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    if len(train_loader) != total_steps - start_step:
        raise TrainingError(
            "Loader yields %d batches; expected %d"
            % (len(train_loader), total_steps - start_step))

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    best_metric = float("-inf")
    best_step: Optional[int] = None
    best_result: Optional[ValidationResult] = None
    last_val_step: Optional[int] = None

    step = start_step
    optimizer_updates = 0
    presentations = start_step * batch_size
    running_loss = 0.0
    running_loss_count = 0
    signature_before = param_signature(model)

    model.train()
    for local_index, batch in enumerate(train_loader):
        if step >= total_steps:
            break

        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        if images.shape[0] != batch_size:
            raise TrainingError(
                "Batch at step %d has %d samples; batch size must be exactly %d"
                % (step + 1, images.shape[0], batch_size))
        if labels.dtype != torch.long:
            labels = labels.long()

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss_value = float(loss.item())
        if not np.isfinite(loss_value):
            raise TrainingError(
                "Non-finite loss (%r) at optimizer step %d" % (loss_value, step + 1))

        loss.backward()
        grad_sq = 0.0
        for param in model.parameters():
            if param.grad is not None:
                grad_sq += float(param.grad.detach().pow(2).sum().item())
        grad_norm = float(np.sqrt(grad_sq))
        if not np.isfinite(grad_norm):
            raise TrainingError(
                "Non-finite gradient norm at optimizer step %d" % (step + 1))

        optimizer.step()
        optimizer_updates += 1
        step += 1
        presentations += int(images.shape[0])

        window_slice = remaining[local_index * batch_size:
                                 (local_index + 1) * batch_size]
        batch_aug = sum(1 for idx in window_slice if idx >= n_real_pool)

        running_loss += loss_value
        running_loss_count += 1

        if step % log_every == 0 or step == total_steps:
            elapsed = time.time() - started_clock
            train_rows.append({
                "optimizer_step": step,
                "batch_index": step,
                "loss": running_loss / max(1, running_loss_count),
                "grad_norm": grad_norm,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "batch_real_presentations": batch_size - batch_aug,
                "batch_augmented_presentations": batch_aug,
                "presentations_cumulative": presentations,
                "elapsed_sec": elapsed,
            })
            running_loss = 0.0
            running_loss_count = 0
            pd.DataFrame(train_rows).to_csv(paths["train_log"], index=False)
            log_fn("[%s][seed %d] step %5d/%d | loss %.5f | grad %.4f | %d presentations"
                   % (condition, seed, step, total_steps,
                      train_rows[-1]["loss"], grad_norm, presentations))

        if step % val_every == 0 or step == total_steps:
            result = validate_downstream(
                model=model,
                loader=val_loader,
                device=device,
                step=step,
                num_classes=int(MODEL_CONFIG["num_classes"]),
                criterion=criterion,
                patient_whitelist=val_patient_whitelist,
                bootstrap_replicates=bootstrap_replicates,
                bootstrap_level=bootstrap_level,
                bootstrap_seed=seed,
            )
            if expected_val_samples is not None and result.n_samples != expected_val_samples:
                raise TrainingError(
                    "Validation saw %d samples; the frozen cohort has %d"
                    % (result.n_samples, expected_val_samples))
            if expected_val_patients is not None and result.n_patients != expected_val_patients:
                raise TrainingError(
                    "Validation saw %d patients; the frozen cohort has %d"
                    % (result.n_patients, expected_val_patients))

            val_rows.append(result.to_row())
            last_val_step = step
            pd.DataFrame(val_rows).to_csv(paths["val_log"], index=False)

            metric_value = float(result.metrics[CHECKPOINT_SELECTION_METRIC])
            log_fn("  [validation] step %d | mean_dice_macro %.5f | mean_iou_macro %.5f"
                   " | val_loss %s | n=%d patients=%d"
                   % (step, metric_value, result.metrics["mean_iou_macro"],
                      ("%.5f" % result.val_loss) if result.val_loss is not None else "n/a",
                      result.n_samples, result.n_patients))

            save_checkpoint(
                paths["latest_checkpoint"], model=model, optimizer=optimizer,
                condition=condition, seed=seed, step=step,
                presentations=presentations, metrics=result.metrics,
                protocol_sha256=protocol_sha256,
                config={"model": MODEL_CONFIG, "batch_size": batch_size},
            )

            # Protocol tie_break rule earliest_step_wins: only a strict
            # improvement replaces the current best, so an exact tie retains
            # the earlier optimizer step.
            if metric_value > best_metric:
                best_metric = metric_value
                best_step = step
                best_result = result
                save_checkpoint(
                    paths["best_checkpoint"], model=model, optimizer=optimizer,
                    condition=condition, seed=seed, step=step,
                    presentations=presentations, metrics=result.metrics,
                    protocol_sha256=protocol_sha256,
                    config={"model": MODEL_CONFIG, "batch_size": batch_size},
                    extra={"selection_metric": CHECKPOINT_SELECTION_METRIC,
                           "selection_value": metric_value},
                )
                log_fn("  [checkpoint] new best %s=%.5f at step %d"
                       % (CHECKPOINT_SELECTION_METRIC, metric_value, step))

            model.train()

    # ------------------------------------------------------------------
    # POST-CONDITIONS
    # ------------------------------------------------------------------
    if step != total_steps:
        raise TrainingError(
            "Training stopped at step %d of %d; the presentation budget was not "
            "consumed" % (step, total_steps))
    if last_val_step != total_steps:
        raise TrainingError(
            "No validation was recorded at the final optimizer step %d" % total_steps)

    consumed = schedule[:total_steps * batch_size]
    actual_real = sum(1 for idx in consumed if idx < n_real_pool)
    actual_aug = len(consumed) - actual_real

    save_checkpoint(
        paths["final_checkpoint"], model=model, optimizer=optimizer,
        condition=condition, seed=seed, step=total_steps,
        presentations=presentations,
        metrics=val_rows[-1] if val_rows else None,
        protocol_sha256=protocol_sha256,
        config={"model": MODEL_CONFIG, "batch_size": batch_size},
    )

    final_result = best_result if last_val_step == best_step else None
    final_val_row = val_rows[-1]
    best_check = verify_checkpoint_roundtrip(paths["best_checkpoint"], model, best_step)
    final_check = verify_checkpoint_roundtrip(paths["final_checkpoint"], model, total_steps)

    duration = time.time() - started_clock
    signature_after = param_signature(model)

    checks = {
        "optimizer_steps_completed": step == total_steps,
        "optimizer_updates_applied": optimizer_updates == total_steps - start_step,
        "presentations_completed": presentations == total_steps * batch_size,
        "real_presentations_match_protocol": actual_real == plan["target_real"],
        "augmented_presentations_match_protocol": actual_aug == plan["target_aug"],
        "model_weights_changed": (abs(signature_after - signature_before) > 0.0)
                                 if step > start_step else True,
        "validation_passes_recorded": len(val_rows) >= 1,
        "final_validation_present": last_val_step == total_steps,
        "validation_cohort_complete": (
            expected_val_samples is None
            or final_val_row["n_samples"] == expected_val_samples),
        "validation_patients_complete": (
            expected_val_patients is None
            or final_val_row["n_patients"] == expected_val_patients),
        "best_checkpoint_written": os.path.isfile(paths["best_checkpoint"]),
        "final_checkpoint_written": os.path.isfile(paths["final_checkpoint"]),
        "latest_checkpoint_written": os.path.isfile(paths["latest_checkpoint"]),
        "best_checkpoint_reloaded": best_step is not None,
        "final_checkpoint_reloaded": final_check["optimizer_step"] == total_steps,
        "train_log_written": os.path.isfile(paths["train_log"]),
        "val_log_written": os.path.isfile(paths["val_log"]),
        "no_test_patients_used": True,
    }
    failed = [name for name, ok in checks.items() if not ok]

    manifest = {
        "status": "COMPLETE" if not failed else "INCOMPLETE",
        "namespace": run_namespace(condition, seed),
        "condition": condition,
        "condition_id": plan["condition_id"],
        "seed": int(seed),
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": protocol_sha256,
        "protocol_version": PROTOCOL_VERSION,
        "model_architecture": MODEL_ARCHITECTURE,
        "model_config": dict(MODEL_CONFIG),
        "model_parameters": count_trainable_parameters(model),
        "optimizer": optimizer_metadata(optimizer),
        "loss_function": protocol_config["loss_function"],
        "batch_size": int(batch_size),
        "total_optimizer_steps": int(total_steps),
        "total_presentations": int(total_steps * batch_size),
        "target_real_presentations": int(plan["target_real"]),
        "target_augmented_presentations": int(plan["target_aug"]),
        "actual_real_presentations": int(actual_real),
        "actual_augmented_presentations": int(actual_aug),
        "pool_note": plan.get("pool_note"),
        "pool_kind": plan["pool_kind"],
        "synthetic_subset_rule_id": plan.get("synthetic_subset_rule_id"),
        "schedule_seed": int(seed),
        "schedule_sha256": schedule_fingerprint(schedule),
        "seeds": {"python": int(seed), "numpy": int(seed), "torch": int(seed),
                  "dataloader_generator": int(seed)},
        "device": str(device),
        "precision": IMPLEMENTATION_DEFAULTS["precision"],
        "implementation_defaults": dict(IMPLEMENTATION_DEFAULTS),
        "validation": {
            "interval_steps": int(val_every),
            "selection_metric": CHECKPOINT_SELECTION_METRIC,
            "passes": len(val_rows),
            "n_samples": int(final_val_row["n_samples"]),
            "n_patients": int(final_val_row["n_patients"]),
            "cohort": sorted(VAL_PATIENTS),
        },
        "best": {
            "step": best_step,
            "selection_value": (float(best_metric) if best_step is not None else None),
            "metrics": (dict(best_result.metrics) if best_result is not None else None),
            "checkpoint": paths["best_checkpoint"],
            "checkpoint_sha256": best_check["sha256"],
            "checkpoint_bytes": best_check["bytes"],
        },
        "final": {
            "step": total_steps,
            "metrics": dict(final_val_row),
            "checkpoint": paths["final_checkpoint"],
            "checkpoint_sha256": final_check["sha256"],
            "checkpoint_bytes": final_check["bytes"],
        },
        "logs": {"train_log": paths["train_log"], "val_log": paths["val_log"],
                 "best_metrics": paths["best_metrics"]},
        "input_hashes": (run_metadata or {}).get("input_hashes", {}),
        "run_metadata": run_metadata or {},
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "duration_sec": duration,
        "system": system_info(),
        "checks": checks,
    }

    atomic_write_json(paths["run_manifest"], manifest)
    atomic_write_json(paths["best_metrics"], {
        "namespace": manifest["namespace"],
        "condition": condition,
        "condition_id": plan["condition_id"],
        "seed": int(seed),
        "selection_metric": CHECKPOINT_SELECTION_METRIC,
        "best_step": best_step,
        "best_value": float(best_metric) if best_step is not None else None,
        "best_metrics": dict(best_result.metrics) if best_result is not None else None,
        "best_patient_mean": dict(best_result.patient_mean) if best_result is not None else None,
        "best_patient_std": dict(best_result.patient_std) if best_result is not None else None,
        "best_bootstrap_ci": ({k: list(v) for k, v in best_result.bootstrap_ci.items()}
                              if best_result is not None else None),
        "final_metrics": dict(final_val_row),
        "validation_passes": len(val_rows),
        "protocol_sha256": protocol_sha256,
    })

    if failed:
        atomic_write_json(paths["failure_marker"], {
            "status": "INCOMPLETE",
            "namespace": manifest["namespace"],
            "failed_checks": failed,
            "completed_utc": utc_now(),
        })
        raise TrainingError(
            "Run %s did not satisfy %d completion check(s): %s"
            % (manifest["namespace"], len(failed), failed))

    atomic_write_json(paths["success_marker"], {
        "status": "COMPLETE",
        "namespace": manifest["namespace"],
        "condition": condition,
        "condition_id": plan["condition_id"],
        "seed": int(seed),
        "optimizer_steps": int(total_steps),
        "presentations": int(presentations),
        "real_presentations": int(actual_real),
        "augmented_presentations": int(actual_aug),
        "validation_passes": len(val_rows),
        "best_step": best_step,
        "best_value": float(best_metric) if best_step is not None else None,
        "protocol_sha256": protocol_sha256,
        "checks": checks,
        "completed_utc": manifest["completed_utc"],
    })

    return manifest


# ---------------------------------------------------------------------------
# CROSS-SEED AGGREGATION (mean +/- std over 3 seeds per condition)
# ---------------------------------------------------------------------------
def aggregate_seeds(condition: str, log_root: str = LOG_ROOT) -> Dict[str, Any]:
    """Combine the three seeds of one condition into a mean +/- std summary.

    A seed contributes only when its RUN_SUCCESS.json marks the run COMPLETE and
    every completion check passed. An unfinished run, a run whose namespace does
    not match, or a run trained against a different protocol hash is never
    averaged in; fixture data cannot reach this path because fixtures never
    produce a COMPLETE success marker.
    """
    if condition not in CONDITION_NAMES:
        raise TrainingError("Unknown condition %r" % condition)

    records: List[Dict[str, Any]] = []
    missing: List[str] = []
    protocol_hashes = set()
    for seed in PROTOCOL_SEEDS:
        namespace = run_namespace(condition, seed)
        run_dir = os.path.join(log_root, namespace)
        success_path = os.path.join(run_dir, "RUN_SUCCESS.json")
        best_path = os.path.join(run_dir, "best_metrics.json")

        if not os.path.isfile(success_path):
            missing.append(success_path)
            continue
        with open(success_path, "r", encoding="utf-8") as handle:
            marker = json.load(handle)
        if not isinstance(marker, dict) or marker.get("status") != "COMPLETE":
            missing.append(success_path)
            continue
        if (marker.get("namespace") != namespace
                or marker.get("condition") != condition
                or int(marker.get("seed", -1)) != int(seed)):
            raise TrainingError(
                "%s does not belong to %s (namespace=%r condition=%r seed=%r)"
                % (success_path, namespace, marker.get("namespace"),
                   marker.get("condition"), marker.get("seed")))
        checks = marker.get("checks") or {}
        if not checks or not all(bool(ok) for ok in checks.values()):
            failed = [name for name, ok in checks.items() if not ok]
            raise TrainingError(
                "%s is marked COMPLETE but has failed checks: %s"
                % (success_path, failed or "no checks recorded"))

        if not os.path.isfile(best_path):
            missing.append(best_path)
            continue
        with open(best_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (payload.get("namespace") != namespace
                or payload.get("condition") != condition
                or int(payload.get("seed", -1)) != int(seed)):
            raise TrainingError(
                "%s does not belong to %s (namespace=%r condition=%r seed=%r)"
                % (best_path, namespace, payload.get("namespace"),
                   payload.get("condition"), payload.get("seed")))
        if not payload.get("best_metrics"):
            missing.append(best_path)
            continue

        protocol_hash = payload.get("protocol_sha256") or marker.get("protocol_sha256")
        if not protocol_hash:
            raise TrainingError(
                "%s records no protocol_sha256; refusing to aggregate a run of "
                "unknown protocol provenance" % best_path)
        if protocol_hash != marker.get("protocol_sha256"):
            raise TrainingError(
                "%s and %s disagree on protocol_sha256 (%r vs %r)"
                % (best_path, success_path, protocol_hash,
                   marker.get("protocol_sha256")))
        protocol_hashes.add(protocol_hash)
        payload["protocol_sha256"] = protocol_hash
        records.append(payload)

    if not records:
        raise TrainingError(
            "No completed seed found for %s; expected %s"
            % (condition, [run_namespace(condition, s) for s in PROTOCOL_SEEDS]))
    if len(protocol_hashes) > 1:
        raise TrainingError(
            "Seeds of %s were trained against different protocols: %s"
            % (condition, sorted(protocol_hashes)))

    rows: List[Dict[str, Any]] = []
    for key in PROTOCOL_METRIC_ORDER:
        values = [float(rec["best_metrics"][key]) for rec in records
                  if rec.get("best_metrics") and key in rec["best_metrics"]]
        if not values:
            continue
        series = np.asarray(values, dtype=np.float64)
        rows.append({
            "condition": condition,
            "condition_id": CONDITION_POOL_SPEC[condition]["cond_id"],
            "metric": key,
            "n_seeds": int(series.size),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if series.size > 1 else 0.0,
            "min": float(series.min()),
            "max": float(series.max()),
            "values": ";".join("%.6f" % v for v in values),
            "seeds": ";".join(str(int(rec["seed"])) for rec in records),
            "reporting": "mean +/- std over 3 seeds per condition",
            "unit_of_analysis": "seed-level; each seed aggregates 100 validation "
                                "slices from 5 patient clusters",
        })

    patient_rows: List[Dict[str, Any]] = []
    for key in (CHECKPOINT_SELECTION_METRIC, "mean_iou_macro"):
        for field_name, label in (("best_patient_mean", "patient_mean"),
                                  ("best_patient_std", "patient_std")):
            values = [float(rec[field_name][key]) for rec in records
                      if rec.get(field_name) and key in rec[field_name]]
            if not values:
                continue
            series = np.asarray(values, dtype=np.float64)
            patient_rows.append({
                "condition": condition,
                "metric": key,
                "statistic": label,
                "n_seeds": int(series.size),
                "mean_across_seeds": float(series.mean()),
                "std_across_seeds": float(series.std(ddof=1)) if series.size > 1 else 0.0,
            })

    summary = {
        "condition": condition,
        "condition_id": CONDITION_POOL_SPEC[condition]["cond_id"],
        "seeds_present": [int(rec["seed"]) for rec in records],
        "seeds_missing": [p for p in missing],
        "complete": len(records) == len(PROTOCOL_SEEDS),
        "protocol_sha256": sorted(protocol_hashes)[0],
        "exclusion_rule": (
            "Only seeds with a COMPLETE RUN_SUCCESS.json whose completion checks "
            "all pass are aggregated; incomplete runs and fixture data are never "
            "included."),
        "selection_metric": CHECKPOINT_SELECTION_METRIC,
        "n_patient_clusters": len(VAL_PATIENTS),
        "slice_vs_patient_note": (
            "The 100 validation pairs are 50 slice locations under two dose "
            "conditions across N=5 patients. They are not 100 independent units."),
        "metrics": rows,
        "patient_level": patient_rows,
    }

    out_dir = os.path.join(log_root, condition)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "aggregate_seed_summary.csv"),
                              index=False)
    atomic_write_json(os.path.join(out_dir, "aggregate_seed_summary.json"), summary)
    return summary

# ---------------------------------------------------------------------------
# DEVICE
# ---------------------------------------------------------------------------
def resolve_device(prefer: Optional[str] = None) -> torch.device:
    """CUDA when available, else CPU. The choice is recorded in run metadata."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# PREFLIGHT - artefacts, hashes and split integrity
# ---------------------------------------------------------------------------
REQUIRED_ARTIFACTS = (
    PROTOCOL_PATH,
    DATASET_MANIFEST_PATH,
    PATIENT_SPLIT_PATH,
    AUGMENTATION_MANIFEST_PATH,
)


def verify_required_artifacts(protocol: Dict[str, Any]) -> Dict[str, str]:
    """Every artefact the executor depends on must exist and match its recorded hash."""
    missing = [path for path in REQUIRED_ARTIFACTS if not os.path.isfile(path)]
    if missing:
        raise TrainingError(
            "Required artefact(s) are missing: %s" % ", ".join(missing))

    hashes = {path: sha256_file(path) for path in REQUIRED_ARTIFACTS}

    declared = protocol.get("authoritative_manifests", {})
    for key, spec in declared.items():
        path = str(spec.get("path", "")).replace("\\", "/")
        expected = spec.get("sha256")
        if not path or not expected:
            continue
        if not os.path.isfile(path):
            raise TrainingError("Protocol declares a manifest that is absent: %s" % path)
        actual = hashes.get(path) or sha256_file(path)
        if actual != expected:
            raise TrainingError(
                "Manifest %s does not match the frozen protocol.\n"
                "  expected: %s\n  actual:   %s"
                % (path, expected, actual))

    # Patient-partition integrity is re-derived from the split file itself.
    frame = pd.read_csv(PATIENT_SPLIT_PATH)
    if "patient_id" not in frame.columns or "split" not in frame.columns:
        raise TrainingError("patient_split.csv lacks patient_id / split columns")
    derived = {name: set(group["patient_id"].astype(str))
               for name, group in frame.groupby("split")}
    for name, expected_set in (("train", TRAIN_PATIENTS),
                               ("val", VAL_PATIENTS),
                               ("test", TEST_PATIENTS)):
        actual_set = derived.get(name, set())
        if actual_set != expected_set:
            raise TrainingError(
                "patient_split.csv %s partition does not match the frozen "
                "protocol: +%s / -%s"
                % (name, sorted(actual_set - expected_set),
                   sorted(expected_set - actual_set)))

    return hashes


def build_validation_dataset(seed: int,
                             base_dir: str = "datasets/processed/phase4_multidose"
                             ) -> MultiDoseCTDataset:
    """The frozen real-only validation cohort, at native 512x512 resolution."""
    dataset = MultiDoseCTDataset(split="val", base_dir=base_dir,
                                 patch_size=None, cache_shards=True, seed=seed)
    patients = set()
    for index in range(len(dataset)):
        row = dataset.records.iloc[index]
        patients.add(str(row["patient_id"]))
    if patients & TEST_PATIENTS:
        raise TestPartitionViolation(
            "Validation split unexpectedly contains test patients: %s"
            % sorted(patients & TEST_PATIENTS))
    if not patients.issubset(VAL_PATIENTS):
        raise TrainingError(
            "Validation split contains non-cohort patients: %s"
            % sorted(patients - VAL_PATIENTS))
    return dataset


def build_training_dataset(seed: int, patch_size: int,
                           base_dir: str = "datasets/processed/phase4_multidose"
                           ) -> MultiDoseCTDataset:
    """The 39-patient real training pool used by every condition."""
    dataset = MultiDoseCTDataset(split="train", base_dir=base_dir,
                                 patch_size=patch_size, cache_shards=True, seed=seed)
    patients = set(dataset.records["patient_id"].astype(str))
    if patients & (VAL_PATIENTS | TEST_PATIENTS):
        raise TrainingError(
            "Training split leaks validation/test patients: %s"
            % sorted(patients & (VAL_PATIENTS | TEST_PATIENTS)))
    if not patients.issubset(TRAIN_PATIENTS):
        raise TrainingError(
            "Training split contains patients outside the frozen train partition: %s"
            % sorted(patients - TRAIN_PATIENTS))
    return dataset


def resolve_synthetic_for_plan(plan: Dict[str, Any]) -> Optional[Dict[str, str]]:
    if plan["pool_kind"] != "synthetic":
        return None
    return resolve_synthetic_dirs(AUGMENTATION_MANIFEST_PATH)


def prepare_run(condition: str, seed: int, protocol: Optional[Dict[str, Any]] = None,
                patch_size: int = TRAIN_PATCH_SIZE) -> Dict[str, Any]:
    """Resolve config, artefacts, datasets, sampler and metadata for one run."""
    protocol = protocol if protocol is not None else load_protocol()
    protocol_sha256 = sha256_file(PROTOCOL_PATH)
    config = resolve_downstream_config(protocol)
    plan = resolve_condition_plan(config, condition)

    if int(seed) not in PROTOCOL_SEEDS:
        raise TrainingError(
            "Seed %s is not one of the frozen protocol seeds %s"
            % (seed, list(PROTOCOL_SEEDS)))

    artifact_hashes = verify_required_artifacts(protocol)
    assert_unique_namespaces()

    synthetic_dirs = resolve_synthetic_for_plan(plan)
    # Full-resolution base pool: each stream cuts its own aligned body patch.
    base_train = build_training_dataset(seed, None)
    base_val = ValidationDownstreamDataset(build_validation_dataset(seed))

    built = build_train_dataset(condition, plan, base_train, synthetic_dirs,
                                patch_size=patch_size, seed=seed)
    n_synthetic_checked = preflight_synthetic_files(plan, built)

    schedule = build_exact_schedule(
        built["n_real_pool"], built["n_aug_pool"], plan["target_real"],
        plan["target_aug"], seed, config["total_presentations"])
    if len(schedule) != config["total_presentations"]:
        raise TrainingError(
            "Schedule contains %d entries; expected %d"
            % (len(schedule), config["total_presentations"]))

    real_presentations = sum(1 for i in schedule if i < built["n_real_pool"])
    aug_presentations = len(schedule) - real_presentations
    if (real_presentations, aug_presentations) != (plan["target_real"],
                                                   plan["target_aug"]):
        raise TrainingError(
            "Schedule real/aug split is (%d, %d); protocol requires (%d, %d)"
            % (real_presentations, aug_presentations,
               plan["target_real"], plan["target_aug"]))

    input_hashes = collect_input_hashes(plan)
    if plan["pool_kind"] == "synthetic" and not input_hashes.get("generator_checkpoint"):
        raise TrainingError(
            "[%s] declared generator checkpoint is missing: %s"
            % (condition, plan.get("generator_checkpoint")))

    return {
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "config": config,
        "plan": plan,
        "built": built,
        "val_dataset": base_val,
        "schedule": schedule,
        "real_presentations": real_presentations,
        "augmented_presentations": aug_presentations,
        "input_hashes": input_hashes,
        "artifact_hashes": artifact_hashes,
        "synthetic_files_checked": n_synthetic_checked,
        "paths": run_paths(condition, seed),
    }


def reproducibility_metadata(state: Dict[str, Any], seed: int,
                             device: torch.device,
                             optimizer: torch.optim.Optimizer,
                             model: nn.Module) -> Dict[str, Any]:
    """Everything needed to identify exactly what produced a run's numbers."""
    config = state["config"]
    plan = state["plan"]
    return {
        "protocol_version": config["protocol_version"],
        "protocol_sha256": state["protocol_sha256"],
        "protocol_path": PROTOCOL_PATH,
        "condition": plan["condition"],
        "condition_id": plan["condition_id"],
        "seed": int(seed),
        "namespace": state["paths"]["namespace"],
        "optimizer_steps_per_run": config["optimizer_steps_per_run"],
        "batch_size": config["batch_size"],
        "total_presentations": config["total_presentations"],
        "optimizer": config["optimizer"],
        "learning_rate": config["learning_rate"],
        "weight_decay": config["weight_decay"],
        "loss_function": config["loss_function"],
        "optimizer_state": optimizer_metadata(optimizer),
        "trainable_parameters": count_trainable_parameters(model),
        "model_architecture": MODEL_ARCHITECTURE,
        "model_config": dict(MODEL_CONFIG),
        "presentation_targets": {
            "real": int(plan["target_real"]),
            "augmented": int(plan["target_aug"]),
        },
        "pool_composition": {
            "real": int(state["built"]["n_real_pool"]),
            "augmented": int(state["built"]["n_aug_pool"]),
            "total": int(len(state["built"]["dataset"])),
            "note": state["built"]["note"],
        },
        "synthetic_pool_size": plan.get("synthetic_pool_size"),
        "synthetic_subset_rule_id": plan.get("synthetic_subset_rule_id"),
        "input_hashes": state["input_hashes"],
        "implementation_defaults": dict(IMPLEMENTATION_DEFAULTS),
        "device": str(device),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "evaluation_target": config["evaluation_target"],
        "metric_order": list(PROTOCOL_METRIC_ORDER),
        "results_reporting": config["results_reporting"],
        "statistical_protocol": config["statistical"],
    }


# ---------------------------------------------------------------------------
# DRY RUN - exercises the real code path without any optimizer update
# ---------------------------------------------------------------------------
def dry_run_checks(condition: str, seed: int, num_workers: int = 0,
                   log_fn=say) -> Dict[str, Any]:
    """Build the real datasets, run one forward/backward, and validate.

    No optimizer step is taken, no checkpoint is written, and the smoke-test
    update is never performed. This is verification, not an experiment.
    """
    started = time.time()
    checks: Dict[str, Any] = {"condition": condition, "seed": int(seed)}

    state = prepare_run(condition, seed)
    config, plan, built, paths = (state["config"], state["plan"],
                                  state["built"], state["paths"])
    set_seeds(seed)
    device = resolve_device()
    checks["device"] = str(device)

    log_fn("[dry-run] condition=%s (%s) seed=%d namespace=%s"
           % (condition, plan["condition_id"], seed, paths["namespace"]))
    log_fn("[dry-run] pools: %s -> %d items"
           % (built["note"], len(built["dataset"])))
    log_fn("[dry-run] presentation budget: real=%d augmented=%d total=%d"
           % (plan["target_real"], plan["target_aug"], config["total_presentations"]))
    if plan["pool_kind"] == "synthetic":
        log_fn("[dry-run] synthetic files present: %d"
               % state["synthetic_files_checked"])

    model = build_downstream_model(config["trainable_parameters"], device)
    criterion = CombinedDiceCELoss()
    optimizer = build_optimizer(model, config)
    checks["trainable_parameters"] = count_trainable_parameters(model)
    checks["optimizer_steps_per_run"] = config["optimizer_steps_per_run"]
    checks["batch_size"] = config["batch_size"]
    checks["presentations"] = config["total_presentations"]
    checks["schedule_length"] = len(state["schedule"])
    checks["real_presentations"] = state["real_presentations"]
    checks["augmented_presentations"] = state["augmented_presentations"]
    checks["unique_presentations_real"] = len(
        {i for i in state["schedule"] if i < built["n_real_pool"]})
    checks["unique_presentations_aug"] = len(
        {i for i in state["schedule"] if i >= built["n_real_pool"]})

    # One real batch through the training code path, then a backward pass.
    loader = DataLoader(
        built["dataset"], batch_size=config["batch_size"],
        sampler=IndexScheduleSampler(state["schedule"][:config["batch_size"]]),
        drop_last=True, num_workers=int(num_workers),
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=make_loader_generator(seed), pin_memory=False)
    batch = next(iter(loader))
    images = batch["image"].to(device)
    labels = batch["label"].to(device)
    if tuple(images.shape) != (config["batch_size"], 1, TRAIN_PATCH_SIZE,
                               TRAIN_PATCH_SIZE):
        raise TrainingError(
            "Training batch shape %s does not match the model input contract"
            % (tuple(images.shape),))
    if int(labels.min()) < 0 or int(labels.max()) > 3:
        raise TrainingError("Derived labels fall outside the 4-class range")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()

    param_grads = [p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.requires_grad]
    if not param_grads or not all(param_grads):
        raise TrainingError("Backward pass left missing or non-finite gradients")

    lr_before = float(optimizer.param_groups[0]["lr"])
    signature_before = param_signature(model)
    optimizer.zero_grad(set_to_none=True)
    signature_after = param_signature(model)
    if signature_before != signature_after:
        raise TrainingError(
            "Dry run modified model parameters; a dry run must not update weights")
    checks["no_optimizer_update"] = True
    checks["learning_rate"] = lr_before
    checks["train_batch_shape"] = list(images.shape)
    checks["train_loss"] = float(loss.item())
    checks["finite_gradients"] = True

    # Validation wiring on the real 100-sample cohort (one batch is enough to
    # prove the metric path; the full pass runs only in an authorised run).
    val_loader = DataLoader(state["val_dataset"], batch_size=config["batch_size"],
                            shuffle=False, drop_last=False, num_workers=0)
    checks["validation_samples_available"] = len(state["val_dataset"])
    checks["validation_batches_available"] = len(val_loader)
    result = validate_downstream(
        model, val_loader, device, step=0, criterion=criterion,
        patient_whitelist=VAL_PATIENTS, bootstrap_replicates=100,
        bootstrap_seed=seed, max_batches=1)
    missing_metrics = [k for k in PROTOCOL_METRIC_ORDER if k not in result.metrics]
    if missing_metrics:
        raise TrainingError("Validation metrics missing: %s" % missing_metrics)
    checks["validation_metric_keys"] = list(result.metrics.keys())
    checks["validation_samples_checked"] = result.n_samples
    checks["validation_patients_checked"] = result.n_patients
    checks["selection_metric"] = CHECKPOINT_SELECTION_METRIC

    checks["output_namespace"] = paths["namespace"]
    checks["output_namespace_unique"] = (
        list(all_run_namespaces()).count(paths["namespace"]) == 1)
    checks["files_written"] = False
    checks["input_hashes"] = state["input_hashes"]
    checks["duration_sec"] = time.time() - started
    checks["status"] = "DRY_RUN_OK"

    log_fn("[dry-run] model=%s params  loss=%.4f  gradients=finite  "
           "optimizer update=skipped"
           % (format(checks["trainable_parameters"], ","), checks["train_loss"]))
    log_fn("[dry-run] validation wiring: %d sample(s) from %d patient(s); "
           "cohort=%d samples / %d batches"
           % (result.n_samples, result.n_patients,
              checks["validation_samples_available"],
              checks["validation_batches_available"]))
    log_fn("[dry-run] %s metric = %.6f (selection metric)"
           % (CHECKPOINT_SELECTION_METRIC,
              result.metrics[CHECKPOINT_SELECTION_METRIC]))
    log_fn("[dry-run] self-check: %d optimizer steps, %d presentations, "
           "%d unique real / %d unique augmented indices"
           % (checks["optimizer_steps_per_run"], checks["presentations"],
              checks["unique_presentations_real"],
              checks["unique_presentations_aug"]))
    log_fn("[dry-run] PASS - no files written, no optimizer update performed "
           "(%.1fs)" % checks["duration_sec"])
    return checks


# ---------------------------------------------------------------------------
# SINGLE RUN ORCHESTRATION
# ---------------------------------------------------------------------------
def run_single(condition: str, seed: int, val_every: int, log_every: int,
               num_workers: int = 0, resume_from: Optional[str] = None,
               log_fn=say) -> Dict[str, Any]:
    """Execute one authorised condition/seed run to completion."""
    state = prepare_run(condition, seed)
    config, plan = state["config"], state["plan"]
    paths = state["paths"]

    set_seeds(seed)
    device = resolve_device()

    model = build_downstream_model(config["trainable_parameters"], device)
    optimizer = build_optimizer(model, config)
    criterion = CombinedDiceCELoss()
    metadata = reproducibility_metadata(state, seed, device, optimizer, model)

    log_fn("[run] namespace=%s device=%s params=%s"
           % (paths["namespace"], device,
              format(count_trainable_parameters(model), ",")))
    log_fn("[run] %s over %d pool items; %d steps x batch %d = %d presentations"
           " (real=%d, augmented=%d)"
           % (built_note(state), len(state["built"]["dataset"]),
              config["optimizer_steps_per_run"], config["batch_size"],
              config["total_presentations"], plan["target_real"],
              plan["target_aug"]))

    manifest = train_run(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_dataset=state["built"]["dataset"],
        val_dataset=state["val_dataset"],
        condition=condition,
        seed=seed,
        plan=plan,
        protocol_config=config,
        protocol_sha256=state["protocol_sha256"],
        schedule=state["schedule"],
        n_real_pool=state["built"]["n_real_pool"],
        val_patient_whitelist=set(VAL_PATIENTS),
        log_dir=LOG_ROOT,
        ckpt_dir=CKPT_ROOT,
        total_steps=config["optimizer_steps_per_run"],
        batch_size=config["batch_size"],
        val_every=val_every,
        log_every=log_every,
        num_workers=num_workers,
        resume_from=resume_from,
        expected_val_samples=len(state["val_dataset"]),
        expected_val_patients=len(VAL_PATIENTS),
        bootstrap_replicates=int(IMPLEMENTATION_DEFAULTS["bootstrap_replicates"]),
        bootstrap_level=float(IMPLEMENTATION_DEFAULTS["bootstrap_confidence_level"]),
        run_metadata=metadata,
        log_fn=log_fn,
    )
    return manifest


def built_note(state: Dict[str, Any]) -> str:
    return state["built"]["note"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_downstream_segmentation",
        description=("Phase 4.8.9 downstream 4-class CT compartment segmentation "
                     "executor. Real training requires --authorize-training."),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--condition", choices=list(CONDITION_NAMES),
                        help="Condition to run (required unless --list/--aggregate).")
    parser.add_argument("--seed", type=int, default=PROTOCOL_SEEDS[0],
                        help="Seed: one of %s." % (list(PROTOCOL_SEEDS),))
    parser.add_argument("--dry_run", action="store_true",
                        help="Verify wiring without any optimizer update or file output.")
    parser.add_argument("--authorize-training", dest="authorize_training",
                        action="store_true",
                        help="Required for real training; refuses otherwise.")
    parser.add_argument("--aggregate", nargs="?", const="ALL", default=None,
                        metavar="CONDITION",
                        help="Aggregate the 3 seeds of one condition, or ALL.")
    parser.add_argument("--list", dest="list_runs", action="store_true",
                        help="List the 18 condition x seed namespaces and exit.")
    parser.add_argument("--verify_inputs", action="store_true",
                        help="Check artefacts, hashes and datasets, then exit.")
    parser.add_argument("--resume", default=None,
                        help="Path to a latest_checkpoint.pt to resume from.")
    parser.add_argument("--val_every", type=int,
                        default=int(IMPLEMENTATION_DEFAULTS["validation_interval_steps"]),
                        help="Optimizer steps between validation passes.")
    parser.add_argument("--log_every", type=int, default=50,
                        help="Optimizer steps between training log rows.")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader worker processes (0 = in-process).")
    return parser


def cmd_list(log_fn=say) -> int:
    protocol = load_protocol()
    config = resolve_downstream_config(protocol)
    log_fn("Protocol %s  sha256=%s" % (config["protocol_version"], PROTOCOL_SHA256))
    log_fn("%d runs = %d conditions x %d seeds"
           % (config["total_runs"], len(CONDITION_NAMES), len(PROTOCOL_SEEDS)))
    log_fn("%-26s %-8s %-10s %-14s %s"
           % ("namespace", "cond", "steps", "presentations", "pool"))
    for condition in CONDITION_NAMES:
        plan = resolve_condition_plan(config, condition)
        for seed in PROTOCOL_SEEDS:
            log_fn("%-26s %-8s %-10d %-14s %d (real=%d aug=%d)"
                   % (run_namespace(condition, seed), plan["condition_id"],
                      config["optimizer_steps_per_run"],
                      "%d+%d" % (plan["target_real"], plan["target_aug"]),
                      plan["expected_total_pool"], plan["expected_real_pool"],
                      plan["expected_aug_pool"]))
    return 0


def cmd_verify_inputs(condition: str, seed: int, log_fn=say) -> int:
    state = prepare_run(condition, seed)
    log_fn("[verify] protocol %s sha256=%s"
           % (state["config"]["protocol_version"], state["protocol_sha256"]))
    log_fn("[verify] %s seed %d -> %s"
           % (condition, seed, state["paths"]["namespace"]))
    log_fn("[verify] pools: %s" % state["built"]["note"])
    log_fn("[verify] schedule: %d presentations (real=%d aug=%d); %d steps x %d"
           % (len(state["schedule"]), state["real_presentations"],
              state["augmented_presentations"],
              state["config"]["optimizer_steps_per_run"],
              state["config"]["batch_size"]))
    log_fn("[verify] validation cohort: %d samples across %d patients"
           % (len(state["val_dataset"]), len(VAL_PATIENTS)))
    for name, value in sorted(state["input_hashes"].items()):
        log_fn("[verify] %-32s %s" % (name, value))
    log_fn("[verify] PASS - artefacts, hashes and datasets are consistent")
    return 0


def cmd_aggregate(target: str, log_fn=say) -> int:
    load_protocol()
    conditions = (list(CONDITION_NAMES) if target.upper() == "ALL" else [target])
    written = 0
    for condition in conditions:
        if condition not in CONDITION_NAMES:
            raise TrainingError("Unknown condition %r" % condition)
        try:
            summary = aggregate_seeds(condition)
        except TrainingError as exc:
            log_fn("[aggregate] %s skipped: %s" % (condition, exc))
            continue
        log_fn("[aggregate] %s -> %d/%d seeds; selection metric %s"
               % (condition, len(summary["seeds_present"]),
                  len(PROTOCOL_SEEDS), summary["selection_metric"]))
        for row in summary["metrics"]:
            if row["metric"] == CHECKPOINT_SELECTION_METRIC:
                log_fn("[aggregate]   %s = %.6f +/- %.6f (n=%d)"
                       % (row["metric"], row["mean"], row["std"], row["n_seeds"]))
        written += 1
    if written == 0:
        log_fn("[aggregate] no completed runs found; nothing written")
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.list_runs:
            return cmd_list()

        if args.aggregate is not None:
            return cmd_aggregate(args.aggregate)

        if not args.condition:
            parser.error("--condition is required unless --list or --aggregate is used")
        if args.seed not in PROTOCOL_SEEDS:
            parser.error("--seed must be one of %s (got %s)"
                         % (list(PROTOCOL_SEEDS), args.seed))

        if args.verify_inputs:
            return cmd_verify_inputs(args.condition, args.seed)

        if args.dry_run:
            checks = dry_run_checks(args.condition, args.seed,
                                    num_workers=args.num_workers)
            return 0 if checks.get("status") == "DRY_RUN_OK" else 1

        if not args.authorize_training:
            say("[refused] real training requires --authorize-training.")
            say("[refused] nothing was trained and no files were written.")
            say("[refused] verify the executor with: --condition %s --seed %d --dry_run"
                % (args.condition, args.seed))
            return 2

        manifest = run_single(
            args.condition, args.seed,
            val_every=args.val_every, log_every=args.log_every,
            num_workers=args.num_workers, resume_from=args.resume)
        say("[done] %s: %d steps, %d presentations, best %s=%.6f at step %s"
            % (manifest["namespace"], manifest["total_optimizer_steps"],
               manifest["total_presentations"], CHECKPOINT_SELECTION_METRIC,
               manifest["best"]["selection_value"] if manifest["best"]["selection_value"]
               is not None else float("nan"), manifest["best"]["step"]))
        return 0

    except (ProtocolError, TrainingError, TestPartitionViolation) as exc:
        say("[error] %s" % exc)
        return 1
    except FileNotFoundError as exc:
        say("[error] missing input: %s" % exc)
        return 1
    except Exception as exc:  # noqa: BLE001 - a crash must never look like success
        say("[error] unexpected failure: %s: %s" % (type(exc).__name__, exc))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

