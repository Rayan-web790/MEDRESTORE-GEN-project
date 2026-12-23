"""
MedRestore Gen — Phase 4.3: Multi-Dose CT PyTorch Dataset
Module: scripts/phase4/data/dataset.py

PyTorch Dataset interface for the Phase 4.1 multi-dose dataset.
Supports on-the-fly native-resolution 128x128 body-masked patch sampling for training
and full 512x512 slice extraction for evaluation.
"""

import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from scripts.phase4.data.patch_sampling import extract_body_patch
from scripts.phase4.data.split_loader import get_split_patients


class MultiDoseCTDataset(Dataset):
    """
    Dataset reading from patient .pt shards in datasets/processed/phase4_multidose.
    """
    def __init__(
        self,
        split: str = "train",
        base_dir: str = "datasets/processed/phase4_multidose",
        patch_size: int = 128,
        cache_shards: bool = True,
        seed: int = 42
    ):
        super().__init__()
        self.split = split
        self.base_dir = base_dir
        self.patch_size = patch_size
        self.cache_shards = cache_shards
        self.rng = np.random.default_rng(seed)

        manifest_path = os.path.join(base_dir, "dataset_manifest.csv")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

        allowed_patients = get_split_patients(split, required=True)
        df = pd.read_csv(manifest_path)
        self.records = df[(df["split"] == split) & (df["patient_id"].isin(allowed_patients))].reset_index(drop=True)
        self.shard_cache = {}

        if len(self.records) == 0:
            raise ValueError(f"No records found for split '{split}' in manifest")

    def __len__(self) -> int:
        return len(self.records)

    def _get_shard_data(self, shard_rel_path: str) -> dict:
        if shard_rel_path not in self.shard_cache:
            data = torch.load(shard_rel_path, map_location="cpu", weights_only=False)
            if self.cache_shards:
                self.shard_cache[shard_rel_path] = data
            return data
        return self.shard_cache[shard_rel_path]

    def __getitem__(self, idx: int) -> dict:
        row = self.records.iloc[idx]
        shard_path = row["shard_path"]
        s_rank = int(row["tensor_slice_index"])
        dose_cond = row["dose_condition"]
        d_frac = float(row["dose_fraction"])

        shard_data = self._get_shard_data(shard_path)
        full_slice = shard_data["full_dose_normalized"][s_rank]  # (1, 512, 512)

        if dose_cond == "sim_dose_25pct":
            noisy_slice = shard_data["sim_25pct_normalized"][s_rank]
        elif dose_cond == "sim_dose_10pct":
            noisy_slice = shard_data["sim_10pct_normalized"][s_rank]
        else:
            raise ValueError(f"Unknown dose condition: {dose_cond}")

        # Patch extraction during training if patch_size is set
        if self.patch_size is not None:
            full_patch, noisy_patch = extract_body_patch(
                full_slice,
                noisy_slice,
                patch_size=self.patch_size,
                min_body_fraction=0.35,
                rng=self.rng
            )
        else:
            full_patch = full_slice
            noisy_patch = noisy_slice

        return {
            "sample_id": row["sample_id"],
            "patient_id": row["patient_id"],
            "split": row["split"],
            "slice_index": int(row["slice_index"]),
            "dose_condition": dose_cond,
            "dose_fraction": torch.tensor(d_frac, dtype=torch.float32),
            "full": full_patch.float(),
            "noisy": noisy_patch.float()
        }


def hu_to_norm(hu: torch.Tensor, hu_min: float = -1000.0, hu_max: float = 1500.0) -> torch.Tensor:
    """Clips and normalizes HU tensor to [-1.0, 1.0]."""
    clipped = torch.clamp(hu, hu_min, hu_max)
    return 2.0 * ((clipped - hu_min) / (hu_max - hu_min)) - 1.0


def norm_to_hu(norm: torch.Tensor, hu_min: float = -1000.0, hu_max: float = 1500.0) -> torch.Tensor:
    """Inverts normalized tensor [-1.0, 1.0] back to physical Hounsfield units."""
    return ((norm + 1.0) / 2.0) * (hu_max - hu_min) + hu_min
