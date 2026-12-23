"""Phase 4.11.6 full frozen-validation-cohort verification driver.

Validation split only. Never constructs a test adapter. Runs the verified
Phase 4.11.4 runners over all 100 validation samples, then checks contracts and
writes a verification summary. Any contract failure aborts the run.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.evaluation.checkpoint_registry import (  # noqa: E402
    DOWNSTREAM_CHECKPOINTS,
    RESTORATION_CHECKPOINTS,
    verify_registry_hashes,
)
from scripts.phase4.evaluation.model_adapters import load_restoration_model  # noqa: E402
from scripts.phase4.evaluation.real_data_adapter import (  # noqa: E402
    MANIFEST_PATH,
    MANIFEST_SHA256,
    VAL_PATIENTS,
    validation_adapter,
)
from scripts.phase4.evaluation.validation_runner import (  # noqa: E402
    assert_validation_adapter,
    measure_model_only_latency,
    measure_nlm_latency,
    run_restoration_utility_validation,
    run_restoration_validation,
    run_segmentation_validation,
    run_uncertainty_validation,
)

FROZEN_PROTOCOL = "configs/phase4/frozen_evaluation_protocol.json"
CANDIDATE_PROTOCOL = "configs/phase4/frozen_evaluation_protocol_v1.4.2-pretest-candidate.json"
SPLIT_PATH = "datasets/manifests/patient_split.csv"

EXPECTED_HASHES = {
    FROZEN_PROTOCOL: "74f637ac3f40a00fb269373549eae39cbe01280011e6d6d9f342ba6f7438b05e",
    CANDIDATE_PROTOCOL: "c0c5dce748e5b841450151bfaf88bdc1e623355d613f476d1d43740935323173",
    SPLIT_PATH: "dcf5ac6717399c1ddcf148e2e5baa2ca622407a00759f4398253204c9f6ab787",
    MANIFEST_PATH: MANIFEST_SHA256,
}
TEST_PATIENTS = ("<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>")
OUT_ROOT = "logs/phase4/phase4_11_6_full_validation"
RESTORATION_ARMS = ["P2", "A", "C_lambda_0.05", "C_lambda_0.10", "NLM"]
SMOKE_DIR = "logs/phase4/phase4_11_4_validation_smoke"
UNCERTAINTY_SAMPLE_ID = "C050_sl019_dose10"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")


def write_csv(path: str, rows) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def log(message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print("[%s] %s" % (stamp, message), flush=True)


def snapshot_tree(root: str) -> dict:
    """Path -> (size, mtime_ns) for every file under root, excluding this phase."""
    out = {}
    for base, _, files in os.walk(root):
        for name in files:
            path = os.path.join(base, name)
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            if rel == OUT_ROOT or rel.startswith(OUT_ROOT + "/"):
                continue
            st = os.stat(path)
            out[rel] = (st.st_size, st.st_mtime_ns)
    return out


class VerificationFailure(RuntimeError):
    __test__ = False


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationFailure(message)


def preflight(adapter) -> dict:
    assert_validation_adapter(adapter)
    require(len(adapter) == 100, "validation adapter length %d != 100" % len(adapter))

    hashes = {}
    for path, expected in EXPECTED_HASHES.items():
        actual = sha256_file(path)
        require(actual == expected, "protected hash changed: %s (%s != %s)"
                % (path, actual, expected))
        hashes[path] = {"sha256": actual, "expected": expected, "ok": True}

    mismatches = verify_registry_hashes()
    require(not mismatches, "checkpoint registry mismatches: %s" % (mismatches,))

    records = list(adapter.records)
    keys = [(str(r["patient_id"]), int(r["slice_index"]), str(r["dose_condition"]))
            for r in records]
    require(len(set(keys)) == 100, "duplicate composite keys in validation inventory")

    patients = [str(r["patient_id"]) for r in records]
    require(set(patients) == set(VAL_PATIENTS), "unexpected validation patients")
    for name in TEST_PATIENTS:
        require(not any(name == p for p in patients),
                "test patient %s present in validation inventory" % name)

    by_patient = {}
    for pid, slice_index, dose in keys:
        by_patient.setdefault(pid, {}) \
            .setdefault(slice_index, set()).add(dose)
    distribution = []
    for pid in sorted(by_patient):
        slices = by_patient[pid]
        require(len(slices) == 10, "%s has %d slices, expected 10" % (pid, len(slices)))
        require(all(doses == {"sim_dose_10pct", "sim_dose_25pct"}
                    for doses in slices.values()),
                "%s does not have both doses on every slice" % pid)
        distribution.append({
            "patient_id": pid,
            "n_slices": len(slices),
            "n_samples": 2 * len(slices),
            "slice_indices": sorted(slices),
            "dose_10pct_samples": len(slices),
            "dose_25pct_samples": len(slices),
        })

    dose_counts = {}
    for _, _, dose in keys:
        dose_counts[dose] = dose_counts.get(dose, 0) + 1
    require(dose_counts == {"sim_dose_10pct": 50, "sim_dose_25pct": 50},
            "dose distribution %s != 50/50" % (dose_counts,))

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "split": adapter.split,
        "patients": list(adapter.patient_ids),
        "n_records": len(records),
        "n_unique_keys": len(set(keys)),
        "dose_counts": dose_counts,
        "per_patient": distribution,
        "protected_hashes": hashes,
        "registry_mismatches": mismatches,
        "registry_checkpoints": {
            "restoration": len(RESTORATION_CHECKPOINTS),
            "downstream": len(DOWNSTREAM_CHECKPOINTS),
            "total": len(RESTORATION_CHECKPOINTS) + len(DOWNSTREAM_CHECKPOINTS),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }


def run_all(adapter, progress: dict) -> None:
    # --- Restoration: one arm at a time, all 100 samples -------------------
    for arm in RESTORATION_ARMS:
        key = "restoration_%s" % arm
        progress["phase"] = key
        write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
        started = time.time()
        out_dir = os.path.join(OUT_ROOT, "restoration", "by_arm", arm)
        log("restoration arm %s: start (100 samples)" % arm)
        if arm == "NLM":
            summary = run_restoration_validation(
                adapter, [], out_dir, include_nlm=True, device="cuda:0")
        else:
            summary = run_restoration_validation(
                adapter, [arm], out_dir, include_nlm=False, device="cuda:0")
        elapsed = time.time() - started
        stats = summary["by_arm"][arm]
        require(stats["attempted"] == 100, "%s attempted %d != 100"
                % (arm, stats["attempted"]))
        require(stats["valid"] == 100, "%s valid %d != 100 (failures: %s)"
                % (arm, stats["valid"], stats["failed"]))
        progress.setdefault("completed", {})[key] = {
            "elapsed_sec": round(elapsed, 1), **stats}
        write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
        log("restoration arm %s: done in %.1fs, valid=%d" % (arm, elapsed, stats["valid"]))
        gc.collect()
        torch.cuda.empty_cache()

    # --- Downstream: 18 fixed checkpoints on noisy validation input --------
    progress["phase"] = "segmentation_downstream"
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    started = time.time()
    log("downstream: start (18 checkpoints x 100 samples)")
    downstream = run_segmentation_validation(
        adapter,
        list(DOWNSTREAM_CHECKPOINTS),
        lambda sample, _key: sample["noisy"],
        os.path.join(OUT_ROOT, "segmentation_downstream"),
        experiment="downstream_augmentation",
        device="cuda:0",
    )
    require(downstream["attempted"] == 1800, "downstream attempted %d != 1800"
            % downstream["attempted"])
    require(downstream["valid"] == 1800, "downstream valid %d != 1800"
            % downstream["valid"])
    progress.setdefault("completed", {})["segmentation_downstream"] = {
        "elapsed_sec": round(time.time() - started, 1),
        "attempted": downstream["attempted"], "valid": downstream["valid"]}
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    log("downstream: done in %.1fs, valid=%d"
        % (time.time() - started, downstream["valid"]))
    gc.collect()
    torch.cuda.empty_cache()

    # --- Restoration utility: six arms, one fixed segmenter ----------------
    progress["phase"] = "segmentation_utility"
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    started = time.time()
    log("utility: start (6 arms x 100 samples, fixed real_only/42 segmenter)")
    utility = run_restoration_utility_validation(
        adapter, ("real_only", 42),
        os.path.join(OUT_ROOT, "segmentation_utility"), device="cuda:0")
    require(utility["attempted"] == 600, "utility attempted %d != 600"
            % utility["attempted"])
    require(utility["valid"] == 600, "utility valid %d != 600" % utility["valid"])
    progress.setdefault("completed", {})["segmentation_utility"] = {
        "elapsed_sec": round(time.time() - started, 1),
        "attempted": utility["attempted"], "valid": utility["valid"]}
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    log("utility: done in %.1fs, valid=%d" % (time.time() - started, utility["valid"]))
    gc.collect()
    torch.cuda.empty_cache()

    # --- Timing: one fixed sample, model-only, 3 warm-ups / 5 repeats ------
    progress["phase"] = "timing"
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    idx = next(i for i, s in enumerate(adapter.records)
               if str(s["sample_id"]) == UNCERTAINTY_SAMPLE_ID)
    sample = adapter[idx]
    log("timing: start on sample %s" % sample["sample_id"])
    results = []
    for arm in ("P2", "A", "C_lambda_0.05", "C_lambda_0.10"):
        model, target = load_restoration_model(arm, device="cuda:0")
        result = measure_model_only_latency(arm, model, sample, target)
        result["device"] = "cuda:0"
        result["sample_id"] = sample["sample_id"]
        results.append(result)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    nlm_result = measure_nlm_latency(sample)
    nlm_result["device"] = "cpu"
    nlm_result["sample_id"] = sample["sample_id"]
    results.append(nlm_result)
    write_json(os.path.join(OUT_ROOT, "timing", "timing_validation.json"), {
        "mode": "validation_only_timing",
        "split": "val",
        "patients": list(adapter.patient_ids),
        "n_samples": 1,
        "sample_id": sample["sample_id"],
        "results": results,
    })
    progress.setdefault("completed", {})["timing"] = {"arms": len(results)}
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    log("timing: done")

    # --- Uncertainty: K=5 on the frozen C lambda=.05 arm -------------------
    progress["phase"] = "uncertainty"
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    log("uncertainty: start (K=5, sample %s)" % UNCERTAINTY_SAMPLE_ID)
    uncertainty = run_uncertainty_validation(adapter, idx, device="cuda:0")
    require(uncertainty["k"] == 5, "uncertainty k %s != 5" % uncertainty["k"])
    require(uncertainty["calibrated_predictive_uncertainty"] is False,
            "uncertainty labelled as calibrated")
    require(uncertainty["terminology"].startswith("stochastic sampling variability"),
            "unexpected uncertainty terminology")
    write_json(os.path.join(OUT_ROOT, "uncertainty", "uncertainty_k5_validation.json"),
               uncertainty)
    progress.setdefault("completed", {})["uncertainty"] = {
        "std_mean": uncertainty["std_mean"]}
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
    log("uncertainty: done, std_mean=%.6f" % uncertainty["std_mean"])


def main() -> int:
    os.makedirs(OUT_ROOT, exist_ok=True)
    progress = {"phase": "preflight", "completed": {}, "started_utc":
                datetime.now(timezone.utc).isoformat()}
    write_json(os.path.join(OUT_ROOT, "progress.json"), progress)

    before = {}
    for tree in ("logs/phase4", "reports/phase4_model_development"):
        if os.path.isdir(tree):
            before.update(snapshot_tree(tree))

    try:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        adapter = validation_adapter(cache_shards=True)
        log("adapter ready: %d records, %s" % (len(adapter), adapter.patient_ids))

        info = preflight(adapter)
        write_json(os.path.join(OUT_ROOT, "preflight.json"), info)
        write_csv(os.path.join(OUT_ROOT, "inventory_by_patient.csv"),
                  info["per_patient"])
        write_json(os.path.join(OUT_ROOT, "inventory.json"), {
            "patients": info["patients"],
            "n_records": info["n_records"],
            "dose_counts": info["dose_counts"],
            "per_patient": info["per_patient"],
        })
        log("preflight: 100 records, 5 patients x 10 slices x 2 doses, hashes ok")
        progress["preflight"] = "ok"
        write_json(os.path.join(OUT_ROOT, "progress.json"), progress)

        run_all(adapter, progress)

        # Post-run integrity: protected files unchanged, registry intact,
        # historical outputs untouched, no test identifiers in outputs.
        post_hashes = {path: sha256_file(path) for path in EXPECTED_HASHES}
        for path, expected in EXPECTED_HASHES.items():
            require(post_hashes[path] == expected,
                    "protected file changed during run: %s" % path)
        require(not verify_registry_hashes(), "registry changed during run")

        after = {}
        for tree in ("logs/phase4", "reports/phase4_model_development"):
            if os.path.isdir(tree):
                after.update(snapshot_tree(tree))
        changed = sorted(k for k in before
                         if k in after and before[k] != after[k])
        removed = sorted(set(before) - set(after))
        require(not changed, "historical files modified: %s" % changed[:10])
        require(not removed, "historical files removed: %s" % removed[:10])

        new_files = sorted(set(after) - set(before))
        require(all(k.startswith(OUT_ROOT + "/") for k in new_files),
                "outputs written outside %s: %s"
                % (OUT_ROOT, [k for k in new_files if not k.startswith(OUT_ROOT)][:10]))
        for rel in new_files:
            require(not any(pid in rel for pid in TEST_PATIENTS),
                    "test patient id in output path: %s" % rel)
            if rel.endswith(".json") or rel.endswith(".csv"):
                text = open(os.path.join(ROOT, rel), "r", encoding="utf-8",
                            errors="replace").read()
                for pid in TEST_PATIENTS:
                    require(pid not in text,
                            "test patient %s referenced in %s" % (pid, rel))

        write_json(os.path.join(OUT_ROOT, "protected_hashes.json"), {
            "protected": post_hashes,
            "registry_mismatches": [],
            "historical_files_checked": len(before),
            "historical_files_changed": changed,
            "new_files": len(new_files),
        })

        progress["phase"] = "complete"
        progress["completed"]["integrity"] = {
            "historical_files_checked": len(before),
            "new_files": len(new_files),
        }
        write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
        log("integrity: protected hashes ok, %d historical files untouched, "
            "%d new files isolated" % (len(before), len(new_files)))
        log("DONE")
        return 0
    except Exception as exc:  # noqa: BLE001
        payload = {
            "phase": progress.get("phase"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        write_json(os.path.join(OUT_ROOT, "FAILURE.json"), payload)
        progress["phase"] = "failed"
        progress["failure"] = payload
        write_json(os.path.join(OUT_ROOT, "progress.json"), progress)
        log("FAILED in phase %s: %s" % (payload["phase"], exc))
        print(payload["traceback"], flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
