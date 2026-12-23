"""Phase 4.12 — Authorized held-out test restoration evaluation driver.

Runs the six approved restoration arms over the frozen 100-sample test cohort,
using the two-factor test-access grant, per-sample deterministic seeds, DDIM
50 steps, FP32, cuda:0, plus per-arm timing and K=5 initial-latent uncertainty
for Model C lambda=0.05. Writes outputs under logs/phase4/phase4_12_test_restoration/.

No training, no checkpoint modification, no setting changes.
"""
from __future__ import annotations

import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import csv
import json
import os
import statistics
import time
from collections import defaultdict, OrderedDict

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.chdir(ROOT)

from scripts.phase4.evaluation.test_guards import (
    TEST_PATIENTS, TestAccessError,
    load_test_grant, require_grant_matches, verify_file_sha256,
    verify_patient_rows, assert_tensor_contract,
)
# FORBIDDEN_PATIENTS not in test_guards; define from test_inventory
from scripts.phase4.evaluation.test_inventory import FORBIDDEN_PATIENTS
from scripts.phase4.evaluation.real_data_adapter import ManifestDatasetAdapter, MANIFEST_PATH, MANIFEST_SHA256
from scripts.phase4.evaluation.test_inventory import validate_test_inventory, stable_sample_seed_map, sample_key
from scripts.phase4.evaluation.test_runner import run_restoration_test, ArmSpec
from scripts.phase4.evaluation.model_adapters import (
    load_restoration_model, run_restoration_model, NLMAdapter, require_cuda,
)
from scripts.phase4.evaluation.checkpoint_registry import RESTORATION_CHECKPOINTS, verify_registry_hashes, validate_registry
from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics, aggregate_psnr_body

PROTO_SHA = "1ccdaaeab2d84c945bffef768b7d2fa1bfe452133a21aa94d7cde8a53010d1a0"
MANIFEST_SHA = "ba41200fbb1fb49f293b9aa267f2901306debf0eae5413e3b095a4dcfea12cf8"
GRANT_PATH = "configs/phase4/test_access_grant.json"
OUT_DIR = "logs/phase4/phase4_12_test_restoration"

CURRENT_SEED = {"value": None}


def make_learned_restore(name, model, device):
    def _fn(image, dose):
        seed = CURRENT_SEED["value"]
        out = run_restoration_model(name, model, image, dose, int(seed), device, num_steps=50)
        return out.squeeze(1)  # (1,512,512)
    return _fn


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    token = open(".test_access_token").read().strip()
    os.environ["MEDRESTORE_TEST_ACCESS_TOKEN"] = token

    # --- grant ---
    grant = load_test_grant(GRANT_PATH)
    require_grant_matches(grant, PROTO_SHA, MANIFEST_SHA)
    print("GRANT OK:", grant.authorization_id, grant.expires_utc)

    # --- registry ---
    validate_registry()
    mm = verify_registry_hashes()
    assert not mm, mm
    print("REGISTRY OK: 22 checkpoints verified")

    # --- adapter (test) ---
    adapter = ManifestDatasetAdapter(split="test", patient_ids=list(TEST_PATIENTS))
    manifest_rows = list(adapter.records)  # metadata rows already
    # verify patient rows
    verify_patient_rows(manifest_rows, split="test",
                        allowed_patients=list(TEST_PATIENTS),
                        forbidden_patients=list(FORBIDDEN_PATIENTS),
                        require_exact=True)
    inv = validate_test_inventory(manifest_rows)
    print("INVENTORY OK:", inv["n_records"], inv["patients"])

    # seed map from full cohort
    seed_map = stable_sample_seed_map(manifest_rows)
    print("seed map size:", len(seed_map))

    device = require_cuda("cuda:0")
    print("DEVICE:", device)

    # --- load models ---
    models = {}
    for name in ("P2", "A", "C_lambda_0.05", "C_lambda_0.10"):
        m, dev = load_restoration_model(name, device="cuda:0")
        models[name] = (m, dev)
        print("LOADED", name)

    nlm = NLMAdapter()
    print("NLM ready")

    # --- arms ---
    # restore_fn for learned arms reads CURRENT_SEED
    arms = []
    # Noisy
    arms.append(ArmSpec(name="noisy", checkpoint_path=None, checkpoint_sha256=None,
                        restore_fn=lambda image, dose: image.clone()))
    # NLM
    arms.append(ArmSpec(name="nlm", checkpoint_path=None, checkpoint_sha256=None,
                        restore_fn=lambda image, dose: nlm.denoise(image)))
    for name in ("P2", "A", "C_lambda_0.05", "C_lambda_0.10"):
        m, dev = models[name]
        arms.append(ArmSpec(name=name,
                            checkpoint_path=RESTORATION_CHECKPOINTS[name]["path"],
                            checkpoint_sha256=RESTORATION_CHECKPOINTS[name]["sha256"],
                            restore_fn=make_learned_restore(name, m, dev)))

    # --- custom dataset iterable that sets CURRENT_SEED before yielding ---
    class SeededDataset:
        def __init__(self, adapter, seed_map):
            self.adapter = adapter
            self.seed_map = seed_map
        def __iter__(self):
            for i in range(len(self.adapter)):
                item = self.adapter[i]
                # map full/noisy -> reference/image for runner? runner expects image/reference
                # adapter returns 'full'/'noisy'; runner expects 'image'/'reference'
                pid = str(item["patient_id"])
                sl = int(item["slice_index"])
                dc = str(item["dose_condition"])
                key = sample_key(pid, sl, dc)
                CURRENT_SEED["value"] = self.seed_map[key]
                out = dict(item)
                out["image"] = item["noisy"]
                out["reference"] = item["full"]
                # dose_fraction already tensor
                yield out

    dataset = SeededDataset(adapter, seed_map)

    # --- run restoration via trusted runner ---
    manifest_list = list(adapter.records)
    summary = run_restoration_test(
        dataset=dataset,
        arms=arms,
        output_dir=OUT_DIR,
        grant=grant,
        protocol_sha256=PROTO_SHA,
        dataset_manifest_sha256=MANIFEST_SHA,
        manifest_rows=manifest_list,
        allowed_patients=list(TEST_PATIENTS),
        split="test",
        require_exact_inventory=True,
        require_registry_match=True,
        sample_seed_by_key=seed_map,
    )
    print("RUNNER DONE:", summary["valid"], "valid,", summary["failed"], "failed")

    # --- timing ---
    timing = {}
    # representative sample: first in sorted order
    rep_item = adapter[0]
    rep_image = rep_item["noisy"]
    rep_dose = rep_item["dose_fraction"]
    rep_seed = seed_map[sample_key(str(rep_item["patient_id"]), int(rep_item["slice_index"]), str(rep_item["dose_condition"]))]
    # warmup+measure for each learned arm
    for name in ("P2", "A", "C_lambda_0.05", "C_lambda_0.10"):
        m, dev = models[name]
        # warmup 3
        for _ in range(3):
            run_restoration_model(name, m, rep_image, rep_dose, rep_seed, dev, num_steps=50)
        # measured 5
        times = []
        for _ in range(5):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            run_restoration_model(name, m, rep_image, rep_dose, rep_seed, dev, num_steps=50)
            torch.cuda.synchronize(dev)
            times.append(time.perf_counter() - t0)
        timing[name] = {
            "warmup_calls": 3, "measured_calls": 5,
            "median_sec": float(np.median(times)),
            "iqr_sec": float(np.percentile(times, 75) - np.percentile(times, 25)),
            "mean_sec": float(np.mean(times)),
            "sd_sec": float(np.std(times, ddof=1)),
            "raw_sec": [float(x) for x in times],
        }
    # NLM CPU single-thread
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    # warmup 3
    for _ in range(3):
        nlm.denoise(rep_image)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        nlm.denoise(rep_image)
        times.append(time.perf_counter() - t0)
    timing["NLM"] = {
        "warmup_calls": 3, "measured_calls": 5, "device": "cpu_single_thread",
        "median_sec": float(np.median(times)),
        "iqr_sec": float(np.percentile(times, 75) - np.percentile(times, 25)),
        "mean_sec": float(np.mean(times)),
        "sd_sec": float(np.std(times, ddof=1)),
        "raw_sec": [float(x) for x in times],
    }
    torch.set_num_threads(prev_threads)
    # Noisy: trivial, time a clone
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        rep_image.clone()
        times.append(time.perf_counter() - t0)
    timing["Noisy"] = {"median_sec": float(np.median(times)), "measured_calls": 5,
                       "note": "trivial identity; not a model"}
    with open(os.path.join(OUT_DIR, "timing_results.json"), "w") as f:
        json.dump(timing, f, indent=2)
    print("TIMING DONE")

    # --- K=5 uncertainty for C_lambda_0.05 ---
    unc_model, unc_dev = models["C_lambda_0.05"]
    unc_rows = []
    umap_dir = os.path.join(OUT_DIR, "uncertainty_maps")
    os.makedirs(umap_dir, exist_ok=True)
    for i in range(len(adapter)):
        item = adapter[i]
        pid = str(item["patient_id"])
        sl = int(item["slice_index"])
        dc = str(item["dose_condition"])
        key = sample_key(pid, sl, dc)
        r = seed_map[key]
        noisy = item["noisy"]
        dose = item["dose_fraction"]
        reps = []
        for j in range(5):
            seed = r + 1000 * j
            out = run_restoration_model("C_lambda_0.05", unc_model, noisy, dose, seed, unc_dev, num_steps=50)
            reps.append(out.squeeze().numpy())  # (512,512)
        stack = np.stack(reps, axis=0)  # (5,512,512)
        mean_map = stack.mean(axis=0)
        std_map = stack.std(axis=0, ddof=1)
        std_mean = float(std_map.mean())
        unc_rows.append({
            "sample_key": "%s|%d|%s" % key,
            "patient_id": pid,
            "slice_index": sl,
            "dose_condition": dc,
            "std_mean": std_mean,
            "std_min": float(std_map.min()),
            "std_max": float(std_map.max()),
        })
        np.save(os.path.join(umap_dir, "mean_%s_%d_%s.npy" % (pid, sl, dc)), mean_map.astype(np.float32))
        np.save(os.path.join(umap_dir, "std_%s_%d_%s.npy" % (pid, sl, dc)), std_map.astype(np.float32))
    # write csv
    with open(os.path.join(OUT_DIR, "uncertainty_per_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(unc_rows[0].keys()))
        w.writeheader()
        w.writerows(unc_rows)
    # summary
    std_means = [r["std_mean"] for r in unc_rows]
    unc_summary = {
        "model": "C_lambda_0.05",
        "k": 5,
        "n_samples": len(unc_rows),
        "std_mean_overall": float(np.mean(std_means)),
        "std_mean_sd_across_samples": float(np.std(std_means, ddof=1)),
        "terminology": "stochastic sampling variability under initial-latent perturbation",
        "calibrated_predictive_uncertainty": False,
    }
    with open(os.path.join(OUT_DIR, "uncertainty_summary.json"), "w") as f:
        json.dump(unc_summary, f, indent=2)
    print("UNCERTAINTY DONE")

    # --- patient-level aggregation ---
    # read per-sample csv
    per_sample_path = os.path.join(OUT_DIR, "restoration_per_sample.csv")
    rows = list(csv.DictReader(open(per_sample_path)))
    exclude_agg = {"sample_id","sample_key","patient_id","slice_index","dose_condition",
        "sample_seed","arm","dose_fraction","status","psnr_body_status",
        "psnr_global_status","outside_body_status","fcr_boundary_policy",
        "psnr_body_perfect"}
    metrics_list = [k for k in rows[0].keys() if k not in exclude_agg]
    def _is_num(v):
        try:
            float(v); return True
        except (ValueError, TypeError):
            return False
    metrics_list = [m for m in metrics_list if all(_is_num(r.get(m)) or r.get(m) in ("", None) for r in rows[:5])]
    # patient aggregation
    patient_agg = defaultdict(lambda: defaultdict(list))  # arm -> patient -> list of row dicts
    for r in rows:
        patient_agg[r["arm"]][r["patient_id"]].append(r)

    def mean_or_none(vals):
        vals = [v for v in vals if v is not None and v != ""]
        if not vals:
            return None
        return float(np.mean([float(v) for v in vals]))

    patient_summary = {}
    for arm in sorted(patient_agg):
        p_means = {}
        for pid in sorted(patient_agg[arm]):
            rs = patient_agg[arm][pid]
            p_means[pid] = {}
            for m in metrics_list:
                p_means[pid][m] = mean_or_none([r.get(m) for r in rs])
            p_means[pid]["n_samples"] = len(rs)
        # equal-weight across patients
        arm_mean = {}
        for m in metrics_list:
            vals = [p_means[pid][m] for pid in p_means if p_means[pid][m] is not None]
            arm_mean[m] = float(np.mean(vals)) if vals else None
            arm_mean[m + "_n_patients_finite"] = len(vals)
        patient_summary[arm] = {
            "per_patient": p_means,
            "patient_balanced_mean": arm_mean,
            "n_patients": len(p_means),
        }
    with open(os.path.join(OUT_DIR, "patient_balanced_summary.json"), "w") as f:
        json.dump(patient_summary, f, indent=2, default=str)
    print("PATIENT AGG DONE")

    # --- per-dose breakdown ---
    dose_summary = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        dose_summary[r["arm"]][r["dose_condition"]][r["patient_id"]].append(r)
    dose_out = {}
    for arm in sorted(dose_summary):
        dose_out[arm] = {}
        for dc in sorted(dose_summary[arm]):
            # sample-weighted mean per metric
            rs_all = [r for pid in dose_summary[arm][dc] for r in dose_summary[arm][dc][pid]]
            sm = {}
            for m in metrics_list:
                sm[m] = mean_or_none([r.get(m) for r in rs_all])
            sm["n_samples"] = len(rs_all)
            dose_out[arm][dc] = sm
    with open(os.path.join(OUT_DIR, "per_dose_summary.json"), "w") as f:
        json.dump(dose_out, f, indent=2, default=str)
    print("DOSE BREAKDOWN DONE")

    # --- FCR grid aggregate (primary cell + full grid means) ---
    fcr_keys = [k for k in rows[0].keys() if k.startswith("fcr_t")]
    fcr_agg = {}
    for arm in sorted(set(r["arm"] for r in rows)):
        fcr_agg[arm] = {}
        for k in fcr_keys:
            vals = [float(r[k]) for r in rows if r["arm"] == arm and r.get(k) not in (None, "")]
            fcr_agg[arm][k] = float(np.mean(vals)) if vals else None
    with open(os.path.join(OUT_DIR, "fcr_grid_summary.json"), "w") as f:
        json.dump(fcr_agg, f, indent=2)
    print("FCR GRID DONE")

    print("ALL DONE. Outputs in", OUT_DIR)


if __name__ == "__main__":
    main()
PY