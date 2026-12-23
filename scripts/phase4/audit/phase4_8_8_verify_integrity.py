"""Phase 4.8.8 — read-only integrity verification of synthetic artifacts.

Hashes every generated .pt against the augmentation manifest, verifies the
390-identity subset manifest against the augmentation manifest and the
balanced_even_slice_v1 rule. Writes nothing except stdout JSON.
"""
import csv
import hashlib
import json
import os
from collections import defaultdict, Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
AUG = os.path.join(ROOT, "datasets/manifests/synthetic_augmentation_manifest.csv")
SUB = os.path.join(ROOT, "datasets/manifests/synthetic_0.5x_subset_390.csv")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(p):
    return p.replace("\\", "/")


def main():
    out = {}

    with open(AUG, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out["aug_manifest_rows"] = len(rows)
    out["aug_manifest_columns"] = list(rows[0].keys())

    # Hash every file and compare against the manifest's recorded hash.
    mismatches = []
    missing = []
    size_mismatch = []
    per_variant = Counter()
    manifest_paths = set()
    for r in rows:
        rel = norm(r["synthetic_output_path"]).lstrip("./")
        manifest_paths.add(rel)
        variant = r["generator_variant"]
        per_variant[variant] += 1
        absp = os.path.join(ROOT, rel)
        if not os.path.exists(absp):
            missing.append(rel)
            continue
        actual = sha256_file(absp)
        if actual != r["generated_output_sha256"]:
            mismatches.append({"path": rel, "manifest": r["generated_output_sha256"], "actual": actual})
        asize = os.path.getsize(absp)
        if "generated_output_bytes" in r and r["generated_output_bytes"]:
            if int(r["generated_output_bytes"]) != asize:
                size_mismatch.append(rel)

    out["per_variant_counts"] = dict(per_variant)
    out["files_missing"] = len(missing)
    out["missing_examples"] = missing[:5]
    out["hash_mismatches"] = len(mismatches)
    out["hash_mismatch_examples"] = mismatches[:5]
    out["size_mismatches"] = size_mismatch[:5]

    # Any .pt on disk not covered by the manifest?
    on_disk = set()
    for variant_dir in ("model_c_lambda_0.05", "model_c_lambda_0.00"):
        d = os.path.join(ROOT, "datasets/processed/synthetic", variant_dir)
        for name in os.listdir(d):
            if name.endswith(".pt"):
                on_disk.add(f"datasets/processed/synthetic/{variant_dir}/{name}")
    out["files_on_disk"] = len(on_disk)
    out["on_disk_not_in_manifest"] = sorted(on_disk - manifest_paths)[:5]
    out["manifest_not_on_disk"] = sorted(manifest_paths - on_disk)[:5]

    # Check checkpoint-hash provenance columns point at the frozen checkpoints.
    ckpt_hash_by_variant = defaultdict(set)
    for r in rows:
        ckpt_hash_by_variant[r["generator_variant"]].add(r["generator_checkpoint_sha256"])
    out["ckpt_hash_by_variant"] = {k: sorted(v) for k, v in ckpt_hash_by_variant.items()}

    # ---- subset manifest ------------------------------------------------
    with open(SUB, newline="", encoding="utf-8-sig") as f:
        sub = list(csv.DictReader(f))
    out["subset_rows"] = len(sub)
    out["subset_columns"] = list(sub[0].keys())
    out["subset_unique_sample_ids"] = len({r["sample_id"] for r in sub})
    out["subset_patients"] = len({r["patient_id"] for r in sub})
    out["subset_rule_ids"] = sorted({r["selection_rule_id"] for r in sub})
    out["subset_dose_counts"] = dict(Counter(r["dose_condition"] for r in sub))

    # per-patient identity and slice counts
    per_patient_ids = Counter()
    per_patient_slices = defaultdict(set)
    for r in sub:
        per_patient_ids[r["patient_id"]] += 1
        per_patient_slices[r["patient_id"]].add(int(r["source_slice_index"]))
    out["subset_ids_per_patient_distinct"] = sorted(set(per_patient_ids.values()))
    out["subset_slices_per_patient_distinct"] = sorted({len(v) for v in per_patient_slices.values()})

    # subset hash columns must agree with the augmentation manifest
    aug_hash = {}
    for r in rows:
        rel = norm(r["synthetic_output_path"]).lstrip("./")
        base = os.path.basename(rel)
        aug_hash[(r["generator_variant"], base)] = r["generated_output_sha256"]
    sub_hash_mismatch = 0
    sub_missing_prov = 0
    for r in sub:
        sid = r["sample_id"]
        for variant, col in (
            ("model_c_lambda_0.05", "model_c_lambda_0.05_sha256"),
            ("model_c_lambda_0.00", "model_c_lambda_0.00_sha256"),
        ):
            expect = aug_hash.get((variant, sid + ".pt"))
            got = r.get(col, "").strip()
            if not got:
                sub_missing_prov += 1
            elif expect is None or expect != got:
                sub_hash_mismatch += 1
    out["subset_hash_vs_aug_mismatches"] = sub_hash_mismatch
    out["subset_missing_provenance_cells"] = sub_missing_prov

    # subset must be a subset of the 780-identity pool and satisfy the rule
    all_ids = {os.path.basename(norm(r["synthetic_output_path"])) for r in rows}
    sub_ids = {r["sample_id"] + ".pt" for r in sub}
    out["subset_is_subset_of_pool"] = sub_ids.issubset(all_ids)
    out["subset_pool_size"] = len(all_ids)

    # Rule check: recompute even-slice selection from the augmentation manifest.
    by_patient = defaultdict(list)
    for r in rows:
        by_patient[r["source_patient_id"]].append(
            (int(r["source_slice_index"]), r["dose_condition"], os.path.basename(norm(r["synthetic_output_path"])))
        )
    rule_expected = set()
    rule_patients = 0
    for pid, items in by_patient.items():
        slices = sorted({s for s, _, _ in items})
        keep = set(slices[0::2])  # even positions 0,2,4,6,8
        rule_patients += 1
        for s, dose, fname in items:
            if s in keep:
                rule_expected.add(fname)
    out["rule_expected_size"] = len(rule_expected)
    out["rule_expected_patients"] = rule_patients
    out["rule_matches_manifest"] = rule_expected == sub_ids
    out["rule_only_in_rule"] = len(rule_expected - sub_ids)
    out["rule_only_in_manifest"] = len(sub_ids - rule_expected)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
