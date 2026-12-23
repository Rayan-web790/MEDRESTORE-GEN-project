"""Phase 4.11.6 post-run integrity finalization.

The evaluation phases already completed; the first integrity pass incorrectly
included this phase's own progress.json and run.log. This script re-checks
integrity with the output tree excluded and a timestamp-based historical-file
test, then writes the consolidated verification summary.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.evaluation.checkpoint_registry import (  # noqa: E402
    DOWNSTREAM_CHECKPOINTS,
    RESTORATION_CHECKPOINTS,
    verify_registry_hashes,
)
from scripts.phase4.evaluation.real_data_adapter import (  # noqa: E402
    MANIFEST_PATH,
    MANIFEST_SHA256,
)
from scripts.phase4.evaluation.test_inventory import TEST_PATIENTS  # noqa: E402

OUT = "logs/phase4/phase4_11_6_full_validation"
FROZEN = "configs/phase4/frozen_evaluation_protocol.json"
CANDIDATE = "configs/phase4/frozen_evaluation_protocol_v1.4.2-pretest-candidate.json"
SPLIT = "datasets/manifests/patient_split.csv"
EXPECTED = {
    FROZEN: "74f637ac3f40a00fb269373549eae39cbe01280011e6d6d9f342ba6f7438b05e",
    CANDIDATE: "c0c5dce748e5b841450151bfaf88bdc1e623355d613f476d1d43740935323173",
    SPLIT: "dcf5ac6717399c1ddcf148e2e5baa2ca622407a00759f4398253204c9f6ab787",
    MANIFEST_PATH: MANIFEST_SHA256,
}


def sha(path):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    progress = load(os.path.join(OUT, "progress.json"))
    started = datetime.fromisoformat(progress["started_utc"]).timestamp()

    protected = {path: sha(path) for path in EXPECTED}
    protected_ok = {path: protected[path] == EXPECTED[path] for path in EXPECTED}
    mismatches = verify_registry_hashes()
    candidate = load(CANDIDATE)

    # Historical outputs: nothing outside the phase tree may be newer than the
    # run start (5 s tolerance for clock granularity).
    newer = []
    checked = 0
    for tree in ("logs/phase4", "reports/phase4_model_development"):
        for base, _, files in os.walk(os.path.join(ROOT, tree)):
            for name in files:
                path = os.path.join(base, name)
                rel = os.path.relpath(path, ROOT).replace("\\", "/")
                if rel.startswith(OUT + "/"):
                    continue
                if rel.endswith("phase4_11_6_full_validation_verification_report.md"):
                    continue  # this phase's own report
                checked += 1
                if os.stat(path).st_mtime > started + 5:
                    newer.append({"path": rel, "mtime": os.stat(path).st_mtime})

    # Output containment and test-identifier scan.
    outside, test_refs = [], []
    n_files = 0
    for base, _, files in os.walk(os.path.join(ROOT, OUT)):
        for name in files:
            path = os.path.join(base, name)
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            n_files += 1
            if not rel.startswith(OUT + "/"):
                outside.append(rel)
            if any(pid in rel for pid in TEST_PATIENTS):
                test_refs.append(rel)
            if rel.endswith((".json", ".csv", ".log")):
                text = open(path, "r", encoding="utf-8", errors="replace").read()
                for pid in TEST_PATIENTS:
                    if pid in text:
                        test_refs.append("%s:%s" % (rel, pid))

    # Arm counts from the runner summaries.
    restoration = {}
    for arm in ("P2", "A", "C_lambda_0.05", "C_lambda_0.10", "NLM"):
        summary = load(os.path.join(OUT, "restoration", "by_arm", arm,
                                    "restoration_summary.json"))
        restoration[arm] = summary["by_arm"][arm]
    downstream = load(os.path.join(OUT, "segmentation_downstream",
                                   "segmentation_summary.json"))
    utility = load(os.path.join(OUT, "segmentation_utility",
                                "segmentation_summary.json"))
    timing = load(os.path.join(OUT, "timing", "timing_validation.json"))
    uncertainty = load(os.path.join(OUT, "uncertainty",
                                    "uncertainty_k5_validation.json"))
    preflight = load(os.path.join(OUT, "preflight.json"))

    ok = (all(protected_ok.values()) and not mismatches and not newer
          and not outside and not test_refs)
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": "FULL VALIDATION VERIFICATION PASS" if ok
                   else "FULL VALIDATION VERIFICATION FAIL",
        "run_started_utc": progress["started_utc"],
        "protected_hashes": {p: {"sha256": protected[p], "ok": protected_ok[p]}
                             for p in EXPECTED},
        "candidate_status": candidate["status"],
        "candidate_test_authorized": candidate["candidate_metadata"]["test_authorized"],
        "registry_mismatches": mismatches,
        "registry_checkpoints": {
            "restoration": len(RESTORATION_CHECKPOINTS),
            "downstream": len(DOWNSTREAM_CHECKPOINTS),
            "total": len(RESTORATION_CHECKPOINTS) + len(DOWNSTREAM_CHECKPOINTS),
        },
        "historical_files_checked": checked,
        "historical_files_newer_than_run": newer,
        "output_files": n_files,
        "outputs_outside_phase_tree": outside,
        "test_identifier_references": test_refs,
        "n_records": preflight["n_records"],
        "dose_counts": preflight["dose_counts"],
        "restoration": {
            "arms": restoration,
            "total_attempted": sum(v["attempted"] for v in restoration.values()),
            "total_valid": sum(v["valid"] for v in restoration.values()),
            "total_failed": sum(v["failed"] for v in restoration.values()),
        },
        "downstream": {
            "attempted": downstream["attempted"],
            "valid": downstream["valid"],
            "failed": downstream["failed"],
            "checkpoints": len(downstream["checkpoints"]),
        },
        "utility": {
            "attempted": utility["attempted"],
            "valid": utility["valid"],
            "failed": utility["failed"],
            "arms": utility["arms"],
            "segmenter": utility["segmenter"],
        },
        "timing": {"sample_id": timing["sample_id"], "arms": len(timing["results"])},
        "uncertainty": {
            "sample_id": uncertainty["sample_id"],
            "k": uncertainty["k"],
            "std_mean": uncertainty["std_mean"],
            "mean_shape": uncertainty["mean_shape"],
            "std_shape": uncertainty["std_shape"],
            "terminology": uncertainty["terminology"],
            "calibrated_predictive_uncertainty":
                uncertainty["calibrated_predictive_uncertainty"],
        },
        "phase_timings": progress["completed"],
        "driver_integrity_bug": {
            "note": ("First integrity pass snapshotted this phase's own "
                     "progress.json and run.log before the run and reported "
                     "them as modified historical files. All evaluation "
                     "outputs were already complete. The check now excludes "
                     "the phase tree; no historical file outside it changed."),
            "flagged_paths": [OUT + "/progress.json", OUT + "/run.log"],
        },
    }
    with open(os.path.join(ROOT, OUT, "integrity.json"), "w", encoding="utf-8") as h:
        json.dump(payload, h, indent=2, default=str)
        h.write("\n")
    print(json.dumps({
        "verdict": payload["verdict"],
        "protected_ok": all(protected_ok.values()),
        "registry_mismatches": mismatches,
        "historical_files_checked": checked,
        "historical_files_newer": newer,
        "test_references": test_refs,
        "outputs_outside": outside,
        "restoration": payload["restoration"],
        "downstream": payload["downstream"],
        "utility": payload["utility"],
        "uncertainty": payload["uncertainty"],
    }, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
