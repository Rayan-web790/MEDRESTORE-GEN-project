"""
MedRestore Gen - Phase 4.11.4 real dataset adapter.

The adapter reads the authoritative CSV manifest and the existing per-patient
``.pt`` shards. It never renormalizes stored tensors and never falls back to a
different split. Validation-only verification uses the frozen validation
patients <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>.

Test support exists in code, but this module is not invoked on the test split
during Phase 4.11.4.
"""

from __future__ import annotations

import csv
import hashlib
import os
from collections import Counter
from typing import Iterable, Mapping, Optional, Sequence

import torch

from scripts.phase4.evaluation.test_inventory import (
    EXPECTED_TEST_SLICES,
    TEST_PATIENTS,
    InventoryError,
    sample_key,
    validate_test_inventory,
)

from scripts.phase4.data.split_loader import get_split_patients

MANIFEST_PATH = "datasets/processed/phase4_multidose/dataset_manifest.csv"
MANIFEST_SHA256 = "ba41200fbb1fb49f293b9aa267f2901306debf0eae5413e3b095a4dcfea12cf8"
VAL_PATIENTS = tuple(sorted(get_split_patients("val", required=True)))
TRAIN_PATIENTS = get_split_patients("train", required=True)
TEST_PATIENT_SET = frozenset(TEST_PATIENTS)
ALL_PATIENTS = frozenset(TRAIN_PATIENTS | TEST_PATIENT_SET | frozenset(VAL_PATIENTS))
DOSE_CONDITIONS = {
    "sim_dose_10pct": 0.10,
    "sim_dose_25pct": 0.25,
}


class DatasetAdapterError(RuntimeError):
    __test__ = False


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_manifest(path: str) -> list:
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _norm_path(path: str) -> str:
    return os.path.normpath(path).replace("\\", "/")


class ManifestDatasetAdapter:
    """Explicit split/patient adapter over the authoritative manifest."""

    def __init__(self,
                 split: str,
                 patient_ids: Sequence[str],
                 manifest_path: str = MANIFEST_PATH,
                 expected_manifest_sha256: str = MANIFEST_SHA256,
                 require_exact_patients: bool = True,
                 cache_shards: bool = True):
        if split not in ("val", "test"):
            raise DatasetAdapterError("split must be explicitly 'val' or 'test'; got %r" % split)
        self.split = split
        self.patient_ids = tuple(str(p) for p in patient_ids)
        if not self.patient_ids:
            raise DatasetAdapterError("explicit patient_ids are required")
        if len(set(self.patient_ids)) != len(self.patient_ids):
            raise DatasetAdapterError("duplicate patient_ids requested")
        if split == "val" and set(self.patient_ids) != set(VAL_PATIENTS):
            raise DatasetAdapterError("validation patient set must be exactly %s" % (VAL_PATIENTS,))
        if split == "test" and set(self.patient_ids) != set(TEST_PATIENTS):
            raise DatasetAdapterError("test patient set must be exactly %s" % (TEST_PATIENTS,))

        if not os.path.isfile(manifest_path):
            raise DatasetAdapterError("manifest missing: %s" % manifest_path)
        actual_sha = sha256_file(manifest_path)
        if actual_sha != expected_manifest_sha256:
            raise DatasetAdapterError("manifest SHA-256 mismatch: %s != %s"
                                      % (actual_sha, expected_manifest_sha256))

        all_rows = _read_manifest(manifest_path)
        split_rows = [r for r in all_rows if str(r.get("split")) == split]
        if not split_rows:
            raise DatasetAdapterError("no rows for split %r; no fallback is permitted" % split)

        rows = [r for r in split_rows if str(r.get("patient_id")) in set(self.patient_ids)]
        found = {str(r.get("patient_id")) for r in rows}
        missing = set(self.patient_ids) - found
        if missing:
            raise DatasetAdapterError("requested patients missing from %s: %s"
                                      % (split, sorted(missing)))
        if require_exact_patients:
            extra = found - set(self.patient_ids)
            if extra:
                raise DatasetAdapterError("unexpected patients in %s: %s" % (split, sorted(extra)))

        seen = {}
        for i, row in enumerate(rows):
            key = sample_key(row["patient_id"], int(row["slice_index"]),
                             row["dose_condition"])
            if key in seen:
                raise DatasetAdapterError("duplicate manifest key %s" % (key,))
            seen[key] = i
            row["slice_index"] = int(row["slice_index"])
            row["tensor_slice_index"] = int(row["tensor_slice_index"])
            row["dose_fraction"] = float(row["dose_fraction"])

        if split == "test":
            validate_test_inventory(rows)

        for pid in self.patient_ids:
            patient_rows = [r for r in rows if str(r["patient_id"]) == pid]
            slices = {int(r["slice_index"]) for r in patient_rows}
            doses = {str(r["dose_condition"]) for r in patient_rows}
            if len(slices) != 10:
                raise DatasetAdapterError("patient %s has %d slices; expected 10"
                                          % (pid, len(slices)))
            if doses != set(DOSE_CONDITIONS):
                raise DatasetAdapterError("patient %s dose set %s != %s"
                                          % (pid, sorted(doses), sorted(DOSE_CONDITIONS)))
            if len(patient_rows) != 20:
                raise DatasetAdapterError("patient %s has %d records; expected 20"
                                          % (pid, len(patient_rows)))

        expected_count = 100
        if len(rows) != expected_count:
            raise DatasetAdapterError("%s inventory has %d records; expected %d"
                                      % (split, len(rows), expected_count))

        self.records = sorted(rows, key=lambda r: (
            str(r["patient_id"]), int(r["slice_index"]), str(r["dose_condition"])))
        self.sample_keys = tuple(
            sample_key(r["patient_id"], r["slice_index"], r["dose_condition"])
            for r in self.records)
        self.cache_shards = cache_shards
        self._shard_cache = {}
        self.manifest_sha256 = actual_sha

    def __len__(self) -> int:
        return len(self.records)

    def _load_shard(self, rel_path: str) -> dict:
        norm = _norm_path(rel_path)
        expected_part = "/%s/" % self.split
        if expected_part not in "/" + norm:
            raise DatasetAdapterError("shard path %s does not belong to split %s"
                                      % (rel_path, self.split))
        if rel_path not in self._shard_cache:
            if not os.path.isfile(rel_path):
                raise DatasetAdapterError("shard missing: %s" % rel_path)
            data = torch.load(rel_path, map_location="cpu", weights_only=False)
            if str(data.get("split")) != self.split:
                raise DatasetAdapterError("shard split %r != requested %r"
                                          % (data.get("split"), self.split))
            if self.cache_shards:
                self._shard_cache[rel_path] = data
            return data
        return self._shard_cache[rel_path]

    def __getitem__(self, index: int) -> dict:
        row = self.records[int(index)]
        pid = str(row["patient_id"])
        dose = str(row["dose_condition"])
        if dose not in DOSE_CONDITIONS:
            raise DatasetAdapterError("unknown dose condition: %s" % dose)

        data = self._load_shard(row["shard_path"])
        full_all = data["full_dose_normalized"]
        noisy_key = "sim_10pct_normalized" if dose == "sim_dose_10pct" else "sim_25pct_normalized"
        noisy_all = data[noisy_key]
        rank = int(row["tensor_slice_index"])
        if full_all.ndim != 4 or full_all.shape[1:] != (1, 512, 512):
            raise DatasetAdapterError("unexpected full tensor shape %s" % (tuple(full_all.shape),))
        if noisy_all.shape != full_all.shape:
            raise DatasetAdapterError("noisy/full tensor shape mismatch")
        if rank < 0 or rank >= full_all.shape[0]:
            raise DatasetAdapterError("tensor_slice_index %d out of range" % rank)

        if full_all.dtype != torch.float32 or noisy_all.dtype != torch.float32:
            raise DatasetAdapterError("stored shard dtype %s/%s != float32; no silent cast"
                                      % (full_all.dtype, noisy_all.dtype))
        full = full_all[rank].float()
        noisy = noisy_all[rank].float()
        for name, tensor in (("full", full), ("noisy", noisy)):
            if tuple(tensor.shape) != (1, 512, 512):
                raise DatasetAdapterError("%s shape %s != (1,512,512)"
                                          % (name, tuple(tensor.shape)))
            if tensor.dtype != torch.float32:
                raise DatasetAdapterError("%s dtype %s != float32" % (name, tensor.dtype))
            if not torch.isfinite(tensor).all():
                raise DatasetAdapterError("%s contains non-finite values" % name)
            lo, hi = float(tensor.min()), float(tensor.max())
            if lo < -1.0 - 1e-6 or hi > 1.0 + 1e-6:
                raise DatasetAdapterError("%s range [%g,%g] outside [-1,1]" % (name, lo, hi))

        d_frac = float(row["dose_fraction"])
        if abs(d_frac - DOSE_CONDITIONS[dose]) > 1e-9:
            raise DatasetAdapterError("dose fraction %s != %s for %s"
                                      % (d_frac, DOSE_CONDITIONS[dose], dose))

        return {
            "sample_id": str(row["sample_id"]),
            "sample_key": sample_key(pid, int(row["slice_index"]), dose),
            "patient_id": pid,
            "split": self.split,
            "slice_index": int(row["slice_index"]),
            "dose_condition": dose,
            "dose_fraction": torch.tensor(d_frac, dtype=torch.float32),
            "full": full,
            "noisy": noisy,
            "tensor_slice_index": rank,
            "shard_path": str(row["shard_path"]),
        }


def validation_adapter(**kwargs) -> ManifestDatasetAdapter:
    """Explicit validation-only constructor; no split argument exists."""
    kwargs.pop("split", None)
    kwargs.pop("patient_ids", None)
    return ManifestDatasetAdapter(split="val", patient_ids=VAL_PATIENTS, **kwargs)
