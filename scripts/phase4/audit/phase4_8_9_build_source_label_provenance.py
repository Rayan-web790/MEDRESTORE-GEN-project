"""Phase 4.8.9 - build datasets/manifests/synthetic_source_label_provenance.csv.

For every generated synthetic artifact this script records the identity of the
inputs it was derived from and independently recomputes every hash from the
actual files:

  source_input_sha256        degraded/noisy training slice fed to the generator
  full_dose_reference_sha256 unmodified full-dose reference slice
  label_sha256               reference-derived 4-class label map (int8 bytes)
  generated_output_sha256    SHA-256 of the .pt file bytes on disk

Tensor hashes are SHA-256 over contiguous little-endian float32 CPU bytes at
512x512; label hashes are SHA-256 over the uint8 class map. The derived label
is a function of the reference slice only, so it is shared by both generator
variants of the same (patient, slice, dose) identity - that sharing is verified,
not assumed.

Read-only: no manifest, checkpoint, image or split file is modified.
"""

from __future__ import annotations

import hashlib
import os
import sys
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.training.train_downstream_segmentation import (  # noqa: E402
    AUGMENTATION_MANIFEST_PATH,
    DATASET_MANIFEST_PATH,
    TEST_PATIENTS,
    TRAIN_PATIENTS,
    VAL_PATIENTS,
    derive_compartment_labels,
)

OUTPUT_PATH = "datasets/manifests/synthetic_source_label_provenance.csv"

COLUMNS = [
    "generator_variant",
    "generator_checkpoint_sha256",
    "source_patient_id",
    "source_slice_index",
    "dose_condition",
    "dose_fraction",
    "sample_id",
    "generated_output_file",
    "generated_output_sha256",
    "source_input_sha256",
    "full_dose_reference_sha256",
    "label_sha256",
]

EXPECTED_VARIANT_CHECKPOINTS = {
    "model_c_lambda_0.05": "fd66932ae7ae597fb5bf4f889f55aa9aec021f2559878e037c5d2c33f1bc26c8",
    "model_c_lambda_0.00": "216a1a9819c4b092e605df2fc2626d8b8e49e43d92ed875a429627649b088211",
}


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tensor(tensor: torch.Tensor) -> str:
    array = np.ascontiguousarray(tensor.detach().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def sha256_labels(labels: torch.Tensor) -> str:
    array = np.ascontiguousarray(labels.detach().cpu().numpy().astype(np.uint8))
    return hashlib.sha256(array.tobytes()).hexdigest()


def sample_id_for(patient: str, slice_index: int, dose_fraction: float) -> str:
    return "%s_sl%03d_dose%02d" % (patient, int(slice_index),
                                   int(round(float(dose_fraction) * 100)))


def build_index(dataset_manifest: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    train = dataset_manifest[dataset_manifest["split"] == "train"]
    for _, row in train.iterrows():
        sample_id = str(row["sample_id"])
        index[sample_id] = {
            "patient_id": str(row["patient_id"]),
            "slice_index": int(row["slice_index"]),
            "dose_condition": str(row["dose_condition"]),
            "dose_fraction": float(row["dose_fraction"]),
            "shard_path": str(row["shard_path"]),
            "tensor_slice_index": int(row["tensor_slice_index"]),
        }
    return index


def main() -> int:
    dataset_manifest = pd.read_csv(DATASET_MANIFEST_PATH)
    synthetic_manifest = pd.read_csv(AUGMENTATION_MANIFEST_PATH)
    index = build_index(dataset_manifest)

    synthetic_manifest = synthetic_manifest.assign(
        sample_id=[
            sample_id_for(row.source_patient_id, row.source_slice_index,
                          row.dose_fraction)
            for row in synthetic_manifest.itertuples()
        ]
    ).sort_values(["generator_variant", "sample_id"]).reset_index(drop=True)

    unknown = sorted(set(synthetic_manifest["sample_id"]) - set(index))
    if unknown:
        raise SystemExit("Synthetic rows reference unknown sample_ids: %s" % unknown[:5])

    rows = []
    shard_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    cached_shard = None
    for counter, record in enumerate(synthetic_manifest.itertuples(), start=1):
        base = index[record.sample_id]
        patient = base["patient_id"]
        if patient in TEST_PATIENTS or patient in VAL_PATIENTS or patient not in TRAIN_PATIENTS:
            raise SystemExit("Synthetic source %s is not a training patient" % patient)

        shard_path = base["shard_path"]
        if shard_path != cached_shard:
            shard_cache.clear()
            shard_cache[shard_path] = torch.load(shard_path, map_location="cpu",
                                                 weights_only=False)
            cached_shard = shard_path
        shard = shard_cache[shard_path]
        rank = base["tensor_slice_index"]

        full = shard["full_dose_normalized"][rank]
        if base["dose_condition"] == "sim_dose_25pct":
            noisy = shard["sim_25pct_normalized"][rank]
        elif base["dose_condition"] == "sim_dose_10pct":
            noisy = shard["sim_10pct_normalized"][rank]
        else:
            raise SystemExit("Unknown dose condition %s" % base["dose_condition"])

        output_path = str(record.synthetic_output_path).replace("\\", "/")
        if not os.path.isfile(output_path):
            raise SystemExit("Missing generated output: %s" % output_path)
        file_digest = sha256_file(output_path)
        if file_digest != str(record.generated_output_sha256):
            raise SystemExit(
                "Generated output hash mismatch for %s: manifest %s, recomputed %s"
                % (output_path, record.generated_output_sha256, file_digest))

        rows.append({
            "generator_variant": record.generator_variant,
            "generator_checkpoint_sha256": record.generator_checkpoint_sha256,
            "source_patient_id": patient,
            "source_slice_index": base["slice_index"],
            "dose_condition": base["dose_condition"],
            "dose_fraction": base["dose_fraction"],
            "sample_id": record.sample_id,
            "generated_output_file": output_path,
            "generated_output_sha256": file_digest,
            "source_input_sha256": sha256_tensor(noisy),
            "full_dose_reference_sha256": sha256_tensor(full),
            "label_sha256": sha256_labels(derive_compartment_labels(full)),
        })
        if counter % 200 == 0:
            print("  hashed %d / %d artifacts" % (counter, len(synthetic_manifest)))

    frame = pd.DataFrame(rows, columns=COLUMNS)

    # ------------------------------------------------------------------
    # VERIFICATION
    # ------------------------------------------------------------------
    assert len(frame) == 1560, len(frame)
    assert len(frame) == len(synthetic_manifest)

    duplicates = frame.duplicated(["generator_variant", "sample_id"]).sum()
    assert duplicates == 0, "duplicate (variant, sample_id) rows: %s" % duplicates

    for variant, group in frame.groupby("generator_variant"):
        assert len(group) == 780, (variant, len(group))
        expected = EXPECTED_VARIANT_CHECKPOINTS[variant]
        assert set(group["generator_checkpoint_sha256"]) == {expected}, variant

    # Each (patient, slice, dose) identity exists once per variant, twice overall.
    identity_counts = frame.groupby(
        ["source_patient_id", "source_slice_index", "dose_condition"]).size()
    assert set(identity_counts.unique()) == {2}, sorted(set(identity_counts.unique()))
    assert len(identity_counts) == 780

    # 780 degraded source inputs (390 slices x 2 doses), but only 390 distinct
    # full-dose references and 390 label maps: both doses of a slice share them.
    assert frame["source_input_sha256"].nunique() == 780
    assert frame["full_dose_reference_sha256"].nunique() == 390
    assert frame["label_sha256"].nunique() == 390

    label_variants = frame.groupby("label_sha256")["generator_variant"].nunique()
    assert set(label_variants.unique()) == {2}, "labels must be shared by both variants"

    # The same dose identity must hash to the same source bytes in both variants.
    for _, group in frame.groupby("sample_id"):
        assert group["source_input_sha256"].nunique() == 1
        assert group["full_dose_reference_sha256"].nunique() == 1
        assert group["label_sha256"].nunique() == 1

    # Two doses of one slice share the reference (and therefore the label), but
    # never the degraded input. Each slice therefore contributes two distinct
    # degraded sources, and each of those is used once per generator variant.
    per_slice = frame.groupby(["source_patient_id", "source_slice_index"])
    assert len(per_slice) == 390, len(per_slice)
    for key, group in per_slice:
        assert len(group) == 4, (key, len(group))
        assert group["full_dose_reference_sha256"].nunique() == 1, key
        assert group["label_sha256"].nunique() == 1, key
        assert group["source_input_sha256"].nunique() == 2, key

    # A given (slice, dose) degraded input must be identical across variants.
    per_slice_dose = frame.groupby(
        ["source_patient_id", "source_slice_index", "dose_condition"])
    assert len(per_slice_dose) == 780, len(per_slice_dose)
    for key, group in per_slice_dose:
        assert len(group) == 2, (key, len(group))
        assert group["source_input_sha256"].nunique() == 1, key
        assert group["generator_variant"].nunique() == 2, key

    assert not (set(frame["source_patient_id"]) & (VAL_PATIENTS | TEST_PATIENTS))

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False, lineterminator="\n")

    digest = sha256_file(OUTPUT_PATH)
    print("rows=%d variants=%d unique_sources=%d unique_labels=%d"
          % (len(frame), frame["generator_variant"].nunique(),
             frame["source_input_sha256"].nunique(),
             frame["label_sha256"].nunique()))
    print("bytes=%d" % os.path.getsize(OUTPUT_PATH))
    print("sha256=%s" % digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
