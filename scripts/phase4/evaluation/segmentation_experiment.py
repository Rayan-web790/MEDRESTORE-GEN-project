"""
MedRestore Gen - Phase 4.11.3 segmentation experiment matrix.

Two distinct experiments, never combined into one headline number:

A. Downstream augmentation experiment
   6 conditions x 3 seeds = 18 frozen checkpoints. Same untouched real test
   inputs and corresponding HU-threshold-derived four-class compartment
   pseudo-labels for every condition.

B. Restoration utility experiment
   One frozen segmentation checkpoint (real_only, seed 42) for every image-input
   arm: noisy, NLM, P2, A, C lambda=.05, C lambda=.10. No segmenter retraining or
   fine-tuning per arm. This measures transfer to restored inputs, not an
   adapted segmenter.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

from scripts.phase4.evaluation.checkpoint_registry import (
    DOWNSTREAM_CHECKPOINTS,
    DOWNSTREAM_CONDITIONS,
    DOWNSTREAM_SEEDS,
    RESTORATION_UTILITY_SEG_CHECKPOINT,
)

PSEUDO_LABEL_TERM = "HU-threshold-derived four-class compartment pseudo-labels"
PSEUDO_LABEL_DISCLAIMER = (
    "These labels are deterministic HU-band pseudo-labels. They are not human "
    "annotations and not clinically validated anatomical masks."
)

RESTORATION_UTILITY_ARMS = (
    "noisy",
    "nlm",
    "P2",
    "A",
    "C_lambda_0.05",
    "C_lambda_0.10",
)

EXPERIMENT_DOWNSTREAM = "downstream_augmentation"
EXPERIMENT_RESTORATION_UTILITY = "restoration_utility"


class ExperimentError(ValueError):
    __test__ = False


def downstream_matrix(checkpoints: Optional[Mapping] = None) -> list:
    """Return exactly the 18 frozen condition x seed entries."""
    checkpoints = checkpoints if checkpoints is not None else DOWNSTREAM_CHECKPOINTS
    expected = {(c, s) for c in DOWNSTREAM_CONDITIONS for s in DOWNSTREAM_SEEDS}
    if set(checkpoints) != expected:
        raise ExperimentError("downstream matrix must contain exactly 18 entries")
    out = []
    for condition in DOWNSTREAM_CONDITIONS:
        for seed in DOWNSTREAM_SEEDS:
            entry = checkpoints[(condition, seed)]
            out.append({
                "experiment": EXPERIMENT_DOWNSTREAM,
                "condition": condition,
                "seed": int(seed),
                "checkpoint_path": entry["path"],
                "checkpoint_sha256": entry["sha256"],
                "primary_metric": "patient_balanced_macro_dice",
                "secondary_metric": "pooled_cohort_macro_dice",
            })
    return out


def restoration_utility_matrix(seg_checkpoint: Optional[Mapping] = None,
                               arms: Sequence[str] = RESTORATION_UTILITY_ARMS) -> list:
    """Return one row per input arm; all rows share the same segmenter."""
    if tuple(arms) != RESTORATION_UTILITY_ARMS:
        raise ExperimentError("restoration utility arms must be exactly %s"
                              % (RESTORATION_UTILITY_ARMS,))
    if seg_checkpoint is None:
        condition, seed = RESTORATION_UTILITY_SEG_CHECKPOINT
        seg_checkpoint = DOWNSTREAM_CHECKPOINTS[(condition, seed)]
    if not seg_checkpoint.get("path") or not seg_checkpoint.get("sha256"):
        raise ExperimentError("restoration utility segmenter must have path and sha256")

    out = []
    for arm in arms:
        out.append({
            "experiment": EXPERIMENT_RESTORATION_UTILITY,
            "arm": arm,
            "segmentation_checkpoint_path": seg_checkpoint["path"],
            "segmentation_checkpoint_sha256": seg_checkpoint["sha256"],
            "primary_metric": "patient_balanced_macro_dice",
            "pairing": "patient_id, slice_index, dose_condition",
            "retrain_segmenter": False,
            "fine_tune_segmenter": False,
        })
    return out


def validate_downstream_matrix(matrix: Iterable[Mapping]) -> None:
    rows = list(matrix)
    if len(rows) != 18:
        raise ExperimentError("expected 18 downstream rows; got %d" % len(rows))
    seen = set()
    for row in rows:
        key = (str(row.get("condition")), int(row.get("seed")))
        if key in seen:
            raise ExperimentError("duplicate downstream condition/seed %s" % (key,))
        seen.add(key)
    expected = {(c, s) for c in DOWNSTREAM_CONDITIONS for s in DOWNSTREAM_SEEDS}
    if seen != expected:
        raise ExperimentError("unintended downstream combination(s): %s"
                              % sorted(seen - expected))
    if any(row.get("experiment") != EXPERIMENT_DOWNSTREAM for row in rows):
        raise ExperimentError("downstream matrix contains a non-downstream row")


def validate_restoration_utility_matrix(matrix: Iterable[Mapping]) -> None:
    rows = list(matrix)
    if len(rows) != len(RESTORATION_UTILITY_ARMS):
        raise ExperimentError("expected %d restoration utility rows; got %d"
                              % (len(RESTORATION_UTILITY_ARMS), len(rows)))
    arms = tuple(str(row.get("arm")) for row in rows)
    if arms != RESTORATION_UTILITY_ARMS:
        raise ExperimentError("unintended restoration arm order/set: %s" % (arms,))
    if any(row.get("experiment") != EXPERIMENT_RESTORATION_UTILITY for row in rows):
        raise ExperimentError("restoration matrix contains a non-utility row")
    paths = {row.get("segmentation_checkpoint_path") for row in rows}
    shas = {row.get("segmentation_checkpoint_sha256") for row in rows}
    if len(paths) != 1 or len(shas) != 1:
        raise ExperimentError("restoration utility must use exactly one segmenter")
    if any(row.get("retrain_segmenter") or row.get("fine_tune_segmenter") for row in rows):
        raise ExperimentError("segmenter retraining/fine-tuning is not permitted")
