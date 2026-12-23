"""NLM Fold 1 validation evaluation (Stage 3D)."""
import os, sys, json, time, hashlib
import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.evaluation.model_adapters import NLMAdapter
from scripts.phase4.data.dataset import norm_to_hu

FOLD_DETAILS = "reports/research_continuation/stage3a/fold_details.json"
OUT_DIR = os.path.join(ROOT, "experiments/cv_2026/fold_1/nlm")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    os.chdir(ROOT)
    with open(FOLD_DETAILS) as f:
        details = json.load(f)
    fold = details["1"]
    val_ids = fold["val"]
    test_ids = fold["test"]

    os.makedirs(OUT_DIR, exist_ok=True)
    nlm = NLMAdapter()

    # Load validation full slices
    manifest = pd.read_csv("datasets/processed/phase4_multidose/dataset_manifest.csv")
    val_records = manifest[manifest["patient_id"].isin(val_ids)]

    results = []
    start_time = time.time()
    for pid in val_ids:
        pid_records = val_records[val_records["patient_id"] == pid]
        for _, row in pid_records.iterrows():
            shard_path = row["shard_path"]
            import torch as t
            shard = t.load(shard_path, map_location="cpu", weights_only=False)
            s_rank = int(row["tensor_slice_index"])
            full_slice = shard["full_dose_normalized"][s_rank]  # (1,512,512)
            dose_cond = row["dose_condition"]
            if dose_cond == "sim_dose_25pct":
                noisy_slice = shard["sim_25pct_normalized"][s_rank]
            else:
                noisy_slice = shard["sim_10pct_normalized"][s_rank]

            # NLM expects (1,512,512) normalized tensor
            pred = nlm.denoise(noisy_slice)
            # Compute L1 loss in normalized space
            loss = torch.nn.functional.l1_loss(pred, full_slice)

            # Convert to HU for metrics
            f_hu = norm_to_hu(full_slice).numpy()
            p_hu = norm_to_hu(pred).numpy()
            body_mask = f_hu.squeeze() > -900.0
            diff = np.abs(p_hu.squeeze() - f_hu.squeeze())
            mae_body = float(np.mean(diff[body_mask])) if body_mask.any() else float(np.mean(diff))

            results.append({
                "patient_id": pid,
                "slice_index": int(row["slice_index"]),
                "dose_condition": dose_cond,
                "nlm_l1_loss": float(loss.item()),
                "mae_body_hu": mae_body,
            })

    total_time = time.time() - start_time
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(OUT_DIR, "nlm_val_results.csv"), index=False)

    # Summary
    summary = {
        "arm": "NLM",
        "fold_id": 1,
        "n_val_patients": len(val_ids),
        "val_patient_ids": val_ids,
        "test_patient_ids_metadata_only": test_ids,
        "n_val_slices": len(results),
        "mean_l1_loss": float(results_df["nlm_l1_loss"].mean()),
        "mean_mae_body_hu": float(results_df["mae_body_hu"].mean()),
        "runtime_sec": total_time,
        "runtime_min": total_time / 60.0,
        "seed": 42,
        "parameters": "patch_size=7,patch_distance=11,h_factor=2.0,fast_mode=True",
        "checkpoint": "N/A (fixed filter)",
        "device": "CPU",
    }
    with open(os.path.join(OUT_DIR, "nlm_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"NLM Fold 1 complete: {len(results)} slices, {len(val_ids)} patients")
    print(f"Mean L1: {summary['mean_l1_loss']:.5f}, Mean MAE body: {summary['mean_mae_body_hu']:.2f} HU")
    print(f"Runtime: {total_time/60:.2f} min")

    # Save config
    cfg = {
        "arm": "NLM", "fold_id": 1,
        "train_patient_ids": fold["train"],
        "val_patient_ids": val_ids,
        "test_patient_ids_metadata_only": test_ids,
        "parameters": "patch_size=7,patch_distance=11,h_factor=2.0,fast_mode=True",
        "seed": 42, "runtime_sec": total_time,
        "fold_manifest_sha256": sha256_file(FOLD_DETAILS),
    }
    with open(os.path.join(OUT_DIR, "run_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


if __name__ == "__main__":
    main()
