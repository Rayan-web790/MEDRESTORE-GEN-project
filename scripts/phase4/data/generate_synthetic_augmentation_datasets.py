"""
MedRestore Gen — Phase 4.8.5: Synthetic Dataset Generation Pipeline
Script: scripts/phase4/data/generate_synthetic_augmentation_datasets.py

Generates deterministic DDIM-restored CT slices from the 39 authorized training patients
for downstream application model augmentation:
  - 780 slices from Model C lambda=0.05 Final
  - 780 slices from Model C lambda=0.00 Final
  Total = 1,560 synthetic CT images.

Strict Isolation Safeguards:
  - Operates EXCLUSIVELY on split == 'train' (39 authorized patients).
  - ZERO access to validation patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>).
  - ZERO access to held-out test patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>).
  - Deterministic seed policy: seed = 42 + sample_idx per sample.
  - DDIM deterministic 50 steps, eta = 0.0.
  - Exact 1:1 image-to-label correspondence preserved.
"""

import os
import sys
import time
import hashlib
import argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.training.train_downstream_segmentation import derive_compartment_labels

# Authoritative splits
TRAIN_PATIENTS = {
    "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>",
    "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>",
    "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>",
    "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"
}
VAL_PATIENTS = {"<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"}
TEST_PATIENTS = {"<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"}

GENERATOR_CONFIGS = {
    "model_c_lambda_0.05": {
        "lambda_contour": 0.05,
        "checkpoint_path": "checkpoints/phase4/model_c_lambda_0.05/checkpoint_step_12500.pt",
        "expected_sha256": "fd66932ae7ae597fb5bf4f889f55aa9aec021f2559878e037c5d2c33f1bc26c8",
        "output_dir": "datasets/processed/synthetic/model_c_lambda_0.05",
    },
    "model_c_lambda_0.00": {
        "lambda_contour": 0.00,
        "checkpoint_path": "checkpoints/phase4/model_c_lambda_0.00/checkpoint_step_12500.pt",
        "expected_sha256": "216a1a9819c4b092e605df2fc2626d8b8e49e43d92ed875a429627649b088211",
        "output_dir": "datasets/processed/synthetic/model_c_lambda_0.00",
    }
}

MANIFEST_PATH = "datasets/manifests/synthetic_augmentation_manifest.csv"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_generator_checkpoints():
    print("=" * 80)
    print("VERIFYING GENERATOR CHECKPOINT IDENTITIES")
    print("=" * 80)
    for gen_id, cfg in GENERATOR_CONFIGS.items():
        p = cfg["checkpoint_path"]
        if not os.path.exists(p):
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        actual_sha = sha256_file(p)
        expected_sha = cfg["expected_sha256"]
        if actual_sha.lower() != expected_sha.lower():
            raise ValueError(f"Checkpoint hash mismatch for {gen_id}!\n  Expected: {expected_sha}\n  Actual:   {actual_sha}")
        print(f"  [{gen_id}] SHA-256 MATCH: {actual_sha} ✓")


def run_generation(max_samples: int = None, target_generator: str = None):
    verify_generator_checkpoints()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Load training dataset
    train_ds = MultiDoseCTDataset(split="train", patch_size=None, seed=42)
    n_total = len(train_ds)
    print(f"Training dataset loaded: {n_total} slices across {len(TRAIN_PATIENTS)} patients.")
    if n_total != 780:
        raise ValueError(f"Expected 780 training slices, got {n_total}")

    # Verify zero contamination
    for i in range(n_total):
        pid = train_ds[i]["patient_id"]
        if pid in TEST_PATIENTS:
            raise RuntimeError(f"TEST PATIENT DETECTED: {pid} at index {i}")
        if pid in VAL_PATIENTS:
            raise RuntimeError(f"VAL PATIENT DETECTED: {pid} at index {i}")
        if pid not in TRAIN_PATIENTS:
            raise RuntimeError(f"UNKNOWN PATIENT DETECTED: {pid} at index {i}")
    print("Zero test/val patient contamination verified ✓\n")

    os.makedirs("datasets/manifests", exist_ok=True)
    manifest_rows = []
    if os.path.exists(MANIFEST_PATH):
        try:
            df_existing = pd.read_csv(MANIFEST_PATH)
            manifest_rows = df_existing.to_dict(orient="records")
            print(f"Loaded existing manifest with {len(manifest_rows)} records.")
        except Exception as e:
            print(f"Could not load existing manifest: {e}")

    generators_to_run = [target_generator] if target_generator else list(GENERATOR_CONFIGS.keys())

    for gen_id in generators_to_run:
        cfg = GENERATOR_CONFIGS[gen_id]
        lam = cfg["lambda_contour"]
        ckpt_path = cfg["checkpoint_path"]
        ckpt_sha = cfg["expected_sha256"]
        out_dir = cfg["output_dir"]
        os.makedirs(out_dir, exist_ok=True)

        print("=" * 80)
        print(f"GENERATING FOR: {gen_id} (lambda={lam})")
        print(f"  Output directory: {out_dir}")
        print("=" * 80)

        model = ModelC_ContourResidualDDPM(lambda_contour=lam).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        limit = max_samples if max_samples is not None else n_total

        for idx in range(limit):
            item = train_ds[idx]
            sample_id = item["sample_id"]
            patient_id = item["patient_id"]
            slice_index = item["slice_index"]
            dose_cond = item["dose_condition"]
            d_frac = item["dose_fraction"].item()

            out_filename = f"{sample_id}.pt"
            out_path = os.path.join(out_dir, out_filename)

            # Skip if already generated and verified
            if os.path.exists(out_path):
                # Check if in manifest
                exists_in_manifest = any(r.get("synthetic_output_path") == out_path for r in manifest_rows)
                if exists_in_manifest:
                    continue

            # Deterministic per-sample seed
            sample_seed = 42 + idx
            torch.manual_seed(sample_seed)
            np.random.seed(sample_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(sample_seed)

            n_t = item["noisy"].unsqueeze(0).to(device)
            d_t = item["dose_fraction"].unsqueeze(0).to(device)
            f_t = item["full"].unsqueeze(0).to(device)

            t0 = time.perf_counter()
            with torch.no_grad():
                restored = model.restore(n_t, d_t, num_steps=50, use_ddim=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            restored_norm = restored.squeeze(0).cpu()  # (1, 512, 512) float32 in [-1, 1]

            # Save tensor dict
            save_dict = {
                "sample_id": sample_id,
                "patient_id": patient_id,
                "slice_index": int(slice_index),
                "dose_condition": dose_cond,
                "dose_fraction": float(d_frac),
                "generator_variant": gen_id,
                "generator_sha256": ckpt_sha,
                "seed": sample_seed,
                "restored_normalized": restored_norm
            }
            torch.save(save_dict, out_path)
            file_sha = sha256_file(out_path)

            manifest_entry = {
                "synthetic_output_path": out_path,
                "generator_variant": gen_id,
                "generator_checkpoint_sha256": ckpt_sha,
                "source_patient_id": patient_id,
                "source_slice_index": int(slice_index),
                "dose_condition": dose_cond,
                "dose_fraction": float(d_frac),
                "sampling_method": "DDIM",
                "steps": 50,
                "eta": 0.0,
                "seed": sample_seed,
                "output_dimensions": "(1, 512, 512)",
                "dtype": "float32",
                "hu_scaling": "[-1.0, 1.0] -> [-1000.0, 1500.0] HU",
                "generated_output_sha256": file_sha,
                "generation_time_sec": round(t1 - t0, 3)
            }
            manifest_rows.append(manifest_entry)

            if (idx + 1) % 10 == 0 or idx == limit - 1 or idx < 5:
                print(f"  [{gen_id}] {idx+1}/{limit} | {sample_id} ({t1 - t0:.2f}s) -> {out_path}")
                # Save manifest periodically
                pd.DataFrame(manifest_rows).to_csv(MANIFEST_PATH, index=False)

    df_out = pd.DataFrame(manifest_rows)
    df_out.to_csv(MANIFEST_PATH, index=False)
    print(f"\nManifest successfully written to: {MANIFEST_PATH} ({len(df_out)} rows)")
    print(f"Manifest SHA-256: {sha256_file(MANIFEST_PATH)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples for testing")
    parser.add_argument("--generator", type=str, default=None, choices=list(GENERATOR_CONFIGS.keys()))
    args = parser.parse_args()
    run_generation(max_samples=args.max_samples, target_generator=args.generator)
