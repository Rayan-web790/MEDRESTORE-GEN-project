"""Stage 3F: standardized checkpoint selection.

Policy (Stage 3E): select checkpoints using the lowest common validation L1
measured on identical validation images and identical spatial support.
P2+Sobel's combined training objective stays separate from selection.
Test metrics are never used.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from scripts.phase4.stage3f.stage3f_shared_evaluator import verify_checkpoint_hash


@dataclass
class CheckpointRecord:
    model: str
    checkpoint_id: str
    microbatch: Optional[int] = None
    opt_step: Optional[int] = None
    val_l1: Optional[float] = None
    val_combined: Optional[float] = None  # e.g. P2+Sobel combined objective (secondary)
    path: Optional[str] = None
    expected_sha256: Optional[str] = None
    is_milestone: bool = False
    uses_test_metric: bool = False
    extra: dict = field(default_factory=dict)


class CheckpointSelectionError(RuntimeError):
    pass


def _hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(record: CheckpointRecord) -> None:
    """Fail loudly if checkpoint missing or hash mismatch."""
    if record.path is None:
        raise CheckpointSelectionError(f"Checkpoint {record.checkpoint_id} has no path")
    if not os.path.exists(record.path):
        raise CheckpointSelectionError(f"Checkpoint file missing: {record.path}")
    if record.expected_sha256 is not None:
        verify_checkpoint_hash(record.path, record.expected_sha256)
    # corruption: try reading bytes (basic)
    if os.path.getsize(record.path) == 0:
        raise CheckpointSelectionError(f"Checkpoint file is empty/corrupt: {record.path}")


def select_checkpoint(records: List[CheckpointRecord],
                     metric: str = "val_l1",
                     direction: str = "min",
                     tie_break: str = "earliest_step") -> CheckpointRecord:
    """Select a checkpoint by the given metric.

    direction: 'min' or 'max'.
    tie_break: 'earliest_step' keeps the earliest opt_step on exact tie.
    Never uses test metrics: records with uses_test_metric=True are rejected.
    """
    if not records:
        raise CheckpointSelectionError("No checkpoint records provided")
    for r in records:
        if r.uses_test_metric:
            raise CheckpointSelectionError(
                f"Checkpoint {r.checkpoint_id} is marked as using a test metric; "
                "selection on test metrics is forbidden")
        if getattr(r, metric, None) is None:
            raise CheckpointSelectionError(
                f"Checkpoint {r.checkpoint_id} has no {metric}")

    if direction == "min":
        best_val = min(getattr(r, metric) for r in records)
    elif direction == "max":
        best_val = max(getattr(r, metric) for r in records)
    else:
        raise CheckpointSelectionError(f"Unknown direction: {direction}")

    candidates = [r for r in records if getattr(r, metric) == best_val]
    if len(candidates) > 1 and tie_break == "earliest_step":
        # earliest opt_step (then microbatch, then checkpoint_id for determinism)
        def key(r):
            return (r.opt_step if r.opt_step is not None else 10**18,
                    r.microbatch if r.microbatch is not None else 10**18,
                    r.checkpoint_id)
        selected = min(candidates, key=key)
    else:
        selected = candidates[0]
    return selected


def select_by_lowest_val_l1(records: List[CheckpointRecord]) -> CheckpointRecord:
    """Convenience: select by lowest validation L1 (Stage 3E unified policy)."""
    return select_checkpoint(records, metric="val_l1", direction="min",
                            tie_break="earliest_step")


def load_validation_curve(csv_path: str) -> pd.DataFrame:
    """Load a validation metrics CSV (arm, microbatch, opt_step, metric, value)."""
    df = pd.read_csv(csv_path)
    required = {"arm", "microbatch", "opt_step", "metric", "value"}
    if not required.issubset(df.columns):
        raise CheckpointSelectionError(f"Validation CSV missing columns: {required - set(df.columns)}")
    return df


def build_records_from_curve(df: pd.DataFrame, model: str,
                             metric_name: str = "val_loss",
                             path_resolver=None) -> List[CheckpointRecord]:
    """Build CheckpointRecords from a validation curve DataFrame for one model."""
    sub = df[(df["arm"] == model) & (df["metric"] == metric_name)]
    records = []
    for _, r in sub.iterrows():
        path = None
        if path_resolver is not None:
            path = path_resolver(model, int(r["microbatch"]) if pd.notna(r["microbatch"]) else None)
        records.append(CheckpointRecord(
            model=model,
            checkpoint_id=f"{model}_mb{int(r['microbatch']) if pd.notna(r['microbatch']) else 'na'}",
            microbatch=int(r["microbatch"]) if pd.notna(r["microbatch"]) else None,
            opt_step=int(r["opt_step"]) if pd.notna(r["opt_step"]) else None,
            val_l1=float(r["value"]),
        ))
    return records


def ensure_no_test_metric(record: CheckpointRecord) -> None:
    if record.uses_test_metric:
        raise CheckpointSelectionError("Test metric used for checkpoint selection is forbidden")


def compare_selection_metrics(records: List[CheckpointRecord]) -> dict:
    """Return summary of selection: selected id, its val_l1, and runner-up."""
    sel = select_by_lowest_val_l1(records)
    others = [r for r in records if r is not sel]
    runner = min(others, key=lambda r: r.val_l1) if others else None
    return {
        "selected": sel.checkpoint_id,
        "selected_val_l1": sel.val_l1,
        "selected_opt_step": sel.opt_step,
        "runner_up": runner.checkpoint_id if runner else None,
        "runner_up_val_l1": runner.val_l1 if runner else None,
        "n_candidates": len(records),
    }