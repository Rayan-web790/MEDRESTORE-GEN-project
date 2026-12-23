"""Phase 4.13 — Held-out TEST downstream segmentation and restoration utility evaluation.

Runs the 18 frozen downstream checkpoints and the 6-arm restoration utility
experiment on the frozen 100-sample TEST inventory under protocol v1.4.2.

No training, no checkpoint modification, no protocol changes.
"""
from __future__ import annotations

import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import csv
import json
import time
from collections import defaultdict

import numpy as np
import torch

from scripts.phase4.evaluation.test_guards import (
    TEST_PATIENTS, TestAccessError, TestAccessGrant,
    load_test_grant, require_grant_matches, verify_file_sha256,
)
from scripts.phase4.evaluation.test_inventory import (
    validate_test_inventory, stable_sample_seed_map, sample_key,
)
from scripts.phase4.evaluation.real_data_adapter import (
    ManifestDatasetAdapter, MANIFEST_PATH, MANIFEST_SHA256,
)
from scripts.phase4.evaluation.checkpoint_registry import (
    verify_registry_hashes, DOWNSTREAM_CHECKPOINTS, RESTORATION_CHECKPOINTS,
    DOWNSTREAM_CONDITIONS, DOWNSTREAM_SEEDS,
)
from scripts.phase4.evaluation.test_runner import (
    run_segmentation_test, run_restoration_test, SegCheckpointSpec, ArmSpec,
)
from scripts.phase4.evaluation.model_adapters import (
    load_segmentation_model, run_segmentation_model,
    load_restoration_model, run_restoration_model, NLMAdapter, require_cuda,
)
from scripts.phase4.training.train_downstream_segmentation import derive_compartment_labels
from scripts.phase4.evaluation.segmentation_metrics import (
    confusion_matrix, metrics_from_patient_confusion,
)

PROTO_SHA = "1ccdaaeab2d84c945bffef768b7d2fa1bfe452133a21aa94d7cde8a53010d1a0"
MANIFEST_SHA = "ba41200fbb1fb49f293b9aa267f2901306debf0eae5413e3b095a4dcfea12cf8"
GRANT_PATH = "configs/phase4/test_access_grant.json"
OUT_DIR = "logs/phase4/phase4_13_test_downstream"


class TestSegDataset(torch.utils.data.Dataset):
    """Wraps ManifestDatasetAdapter to yield image/label for downstream segmentation."""

    def __init__(self, adapter):
        self.adapter = adapter

    def __len__(self):
        return len(self.adapter)

    def __getitem__(self, index):
        item = self.adapter[int(index)]
        return {
            "sample_id": item["sample_id"],
            "sample_key": item["sample_key"],
            "patient_id": item["patient_id"],
            "slice_index": item["slice_index"],
            "dose_condition": item["dose_condition"],
            "image": item["noisy"],
            "label": derive_compartment_labels(item["full"]),
            "dose_fraction": item["dose_fraction"],
            "full": item["full"],
            "noisy": item["noisy"],
        }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    token = open(".test_access_token").read().strip()
    os.environ["MEDRESTORE_TEST_ACCESS_TOKEN"] = token

    # --- grant ---
    grant = load_test_grant(GRANT_PATH)
    require_grant_matches(grant, PROTO_SHA, MANIFEST_SHA)
    print("GRANT OK:", grant.authorization_id, grant.expires_utc)

    # --- registry ---
    mm = verify_registry_hashes()
    assert not mm, mm
    print("REGISTRY OK: 0 mismatches")

    # --- adapter (test) ---
    adapter = ManifestDatasetAdapter(split="test", patient_ids=list(TEST_PATIENTS))
    manifest_rows = list(adapter.records)
    from scripts.phase4.evaluation.test_inventory import FORBIDDEN_PATIENTS
    from scripts.phase4.evaluation.test_guards import verify_patient_rows
    verify_patient_rows(manifest_rows, split="test",
                        allowed_patients=list(TEST_PATIENTS),
                        forbidden_patients=list(FORBIDDEN_PATIENTS),
                        require_exact=True)
    inv = validate_test_inventory(manifest_rows)
    print("INVENTORY OK:", inv["n_records"], inv["patients"])

    seed_map = stable_sample_seed_map(manifest_rows)
    print("seed map size:", len(seed_map))

    device = require_cuda("cuda:0")
    print("DEVICE:", device)

    test_dataset = TestSegDataset(adapter)

    # --- Downstream 18 checkpoints ---
    down_out = os.path.join(OUT_DIR, "downstream_18")
    os.makedirs(down_out, exist_ok=True)

    # Build SegCheckpointSpec list with predict_fn
    models_cache = {}
    checkpoints = []
    for condition in DOWNSTREAM_CONDITIONS:
        for seed in DOWNSTREAM_SEEDS:
            entry = DOWNSTREAM_CHECKPOINTS[(condition, seed)]
            verify_file_sha256(entry["path"], entry["sha256"],
                               label="checkpoint %s/%d" % (condition, seed))
            if (condition, seed) not in models_cache:
                m, dev = load_segmentation_model(condition, seed, device="cuda:0")
                models_cache[(condition, seed)] = (m, dev)
            m, dev = models_cache[(condition, seed)]

            def make_predict(m, dev):
                def _pred(image):
                    return run_segmentation_model(m, image, dev)
                return _pred

            spec = SegCheckpointSpec(
                condition=condition,
                seed=int(seed),
                checkpoint_path=entry["path"],
                checkpoint_sha256=entry["sha256"],
                predict_fn=make_predict(m, dev),
            )
            checkpoints.append(spec)

    print("Running downstream 18 segmentation...")
    t0 = time.time()
    down_summary = run_segmentation_test(
        dataset=test_dataset,
        checkpoints=checkpoints,
        output_dir=down_out,
        grant=grant,
        protocol_sha256=PROTO_SHA,
        dataset_manifest_sha256=MANIFEST_SHA,
        manifest_rows=manifest_rows,
        allowed_patients=list(TEST_PATIENTS),
        split="test",
        require_exact_inventory=True,
        require_registry_match=True,
    )
    print("Downstream done in %.1fs:" % (time.time() - t0), down_summary["valid"], "valid,", down_summary["failed"], "failed")

    # --- Restoration utility (6 arms) --- manual test implementation
    ru_out = os.path.join(OUT_DIR, "restoration_utility")
    os.makedirs(ru_out, exist_ok=True)
    print("Running restoration utility...")
    t0 = time.time()
    from scripts.phase4.training.train_downstream_segmentation import derive_compartment_labels
    from scripts.phase4.evaluation.segmentation_metrics import (
        confusion_matrix, metrics_from_patient_confusion,
        patient_balanced_summary, pooled_metrics,
    )
    seg_model, seg_dev = load_segmentation_model("real_only", 42, device="cuda:0")
    restoration_models = {}
    for name in ("P2", "A", "C_lambda_0.05", "C_lambda_0.10"):
        restoration_models[name], _ = load_restoration_model(name, device="cuda:0")
    nlm = NLMAdapter()
    arms = ("noisy", "NLM", "P2", "A", "C_lambda_0.05", "C_lambda_0.10")
    confusions = {}
    failures = []
    attempted = 0
    valid = 0
    for idx in range(len(adapter)):
        sample = adapter[idx]
        seed = int(seed_map[sample["sample_key"]])
        label = derive_compartment_labels(sample["full"])
        for arm in arms:
            attempted += 1
            try:
                if arm == "noisy":
                    image = sample["noisy"]
                elif arm == "NLM":
                    image = nlm.denoise(sample["noisy"])
                else:
                    image = run_restoration_model(
                        arm, restoration_models[arm], sample["noisy"],
                        sample["dose_fraction"], seed, seg_dev, num_steps=50).squeeze(0)
                pred = run_segmentation_model(seg_model, image, seg_dev)
                cm = confusion_matrix(pred.numpy(), label.numpy())
                ck = (arm, sample["patient_id"])
                confusions[ck] = confusions.get(ck, np.zeros((4, 4), dtype=np.float64)) + cm
                valid += 1
            except Exception as exc:
                failures.append({
                    "sample_id": sample["sample_id"], "arm": arm,
                    "patient_id": sample["patient_id"],
                    "error_type": type(exc).__name__, "error": str(exc),
                })
    per_patient = []
    for (arm, pid), cm in sorted(confusions.items()):
        m = metrics_from_patient_confusion(cm)
        row = {"experiment": "restoration_utility", "arm": arm, "patient_id": pid}
        row.update(m)
        per_patient.append(row)
    import csv as _csv
    with open(os.path.join(ru_out, "segmentation_per_patient.csv"), "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(per_patient[0].keys()))
        w.writeheader(); w.writerows(per_patient)
    arm_rows = []
    for arm in arms:
        rows = [r for r in per_patient if r["arm"] == arm]
        summary = patient_balanced_summary(rows, metric="macro_dice")
        out = {"experiment": "restoration_utility", "arm": arm}
        out.update(summary)
        if rows:
            pooled = pooled_metrics([confusions[(arm, r["patient_id"])] for r in rows])
            out["pooled_macro_dice"] = pooled["macro_dice"]
            out["pooled_pixel_accuracy"] = pooled["pixel_accuracy"]
            out["n_patients"] = pooled["n_patients"]
        else:
            out["pooled_macro_dice"] = None
            out["pooled_pixel_accuracy"] = None
            out["n_patients"] = 0
        arm_rows.append(out)
    with open(os.path.join(ru_out, "segmentation_by_arm.csv"), "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(arm_rows[0].keys()))
        w.writeheader(); w.writerows(arm_rows)
    if failures:
        with open(os.path.join(ru_out, "segmentation_failures.csv"), "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(failures[0].keys()))
            w.writeheader(); w.writerows(failures)
    ru_summary = {
        "mode": "test_restoration_utility",
        "experiment": "restoration_utility",
        "split": "test",
        "patients": sorted(set(p for (_, p) in confusions.keys()) or []),
        "n_samples": len(adapter),
        "arms": list(arms),
        "segmenter": {"condition": "real_only", "seed": 42},
        "attempted": attempted,
        "valid": valid,
        "failed": len(failures),
    }
    with open(os.path.join(ru_out, "segmentation_summary.json"), "w") as f:
        json.dump(ru_summary, f, indent=2, default=str)
    print("Restoration utility done in %.1fs:" % (time.time() - t0), valid, "valid,", len(failures), "failed")

    # Save a combined manifest of outputs
    combined = {
        "downstream_summary": down_summary,
        "restoration_utility_summary": ru_summary,
        "output_dir": OUT_DIR,
    }
    with open(os.path.join(OUT_DIR, "phase4_13_combined_summary.json"), "w") as f:
        json.dump(combined, f, indent=2, default=str)
    print("ALL DONE. Outputs in", OUT_DIR)


if __name__ == "__main__":
    main()
PY