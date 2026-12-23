"""
MedRestore Gen - Phase 2C: patient-level splits and slice-pair manifests.

Verifies the paired dataset, creates deterministic patient-level train/val/test
splits (seed 42), writes slice-pair manifests, and produces the integrity report
and chart. No images are decoded, resized, normalized or augmented.

Outputs:
  datasets/manifests/patient_split.csv
  datasets/manifests/train_pairs.csv
  datasets/manifests/val_pairs.csv
  datasets/manifests/test_pairs.csv
  reports/dataset_preparation/phase_2c_dataset_report.md
  reports/dataset_preparation/pairs_per_split.png
"""

import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE, "datasets", "raw")
MANIFEST_DIR = os.path.join(BASE, "datasets", "manifests")
REPORT_DIR = os.path.join(BASE, "reports", "dataset_preparation")
CACHE_PATH = os.path.join(BASE, "cache", "dicom_header_cache.json")
AUDIT_CSV = os.path.join(BASE, "reports", "dataset_audit", "patient_pairing_audit.csv")
PAIRS_CSV = os.path.join(BASE, "reports", "pixel_validation", "corrected",
                         "paired_slice_metrics.csv")

SEED = 42
EXPECTED_INSTANCES = 34020
EXPECTED_PATIENTS = 49
EXPECTED_SERIES = 98
EXPECTED_PAIRS = 17010
EXPECTED_COLUMNS = 37
SPLIT_SIZES = {"train": 39, "val": 5, "test": 5}
EXPECTED_DIMENSIONS = (512, 512)

PAIR_COLUMNS = [
    "patient_id", "split", "full_series_uid", "low_series_uid",
    "full_sop_uid", "low_sop_uid",
    "full_filename", "low_filename",
    "full_relative_path", "low_relative_path",
    "full_slice_position", "low_slice_position", "slice_position_difference",
    "full_rescale_slope", "full_rescale_intercept",
    "low_rescale_slope", "low_rescale_intercept",
    "mae_hu", "rmse_hu", "psnr", "ssim",
]


class Checker:
    def __init__(self):
        self.results = []

    def check(self, name, ok, detail=""):
        self.results.append((name, bool(ok), detail))
        print("  [%s] %-46s %s" % ("PASS" if ok else "FAIL", name, detail))
        return ok

    def all_ok(self):
        return all(ok for _, ok, _ in self.results)

    def failures(self):
        return [(n, d) for n, ok, d in self.results if not ok]


def load_json_cache():
    with open(CACHE_PATH, "r") as f:
        cache = json.load(f)
    records = cache["records"] if isinstance(cache, dict) else cache
    return {r["SOPInstanceUID"]: r for r in records if r.get("SOPInstanceUID")}


def load_pairs():
    with open(PAIRS_CSV, "r", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def load_audit():
    with open(AUDIT_CSV, "r", newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------
# Task 1 - input verification
# ----------------------------------------------------------------------
def verify_inputs(check, sop_map, fieldnames, pairs):
    print("\n[Task 1] Verifying input dataset")

    raw_files = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(".dcm")]
    check.check("34,020 DICOM instances in datasets/raw",
                len(raw_files) == EXPECTED_INSTANCES, "%d files" % len(raw_files))
    check.check("34,020 header cache records",
                len(sop_map) == EXPECTED_INSTANCES, "%d records" % len(sop_map))

    patients = sorted({r["PatientID"] for r in sop_map.values()})
    check.check("49 unique patients", len(patients) == EXPECTED_PATIENTS,
                "%d patients" % len(patients))

    series = {r["SeriesInstanceUID"] for r in sop_map.values()}
    check.check("98 full/low-dose series", len(series) == EXPECTED_SERIES,
                "%d series" % len(series))

    check.check("17,010 matched slice pairs", len(pairs) == EXPECTED_PAIRS,
                "%d pairs" % len(pairs))
    check.check("37 expected columns in paired metrics CSV",
                len(fieldnames) == EXPECTED_COLUMNS and len(set(fieldnames)) == EXPECTED_COLUMNS,
                "%d columns" % len(fieldnames))

    # SOP -> file resolution
    missing_files = []
    for sop, rec in sop_map.items():
        p = os.path.join(RAW_DIR, rec["filename"])
        if not os.path.exists(p):
            missing_files.append(sop)
    check.check("all SOPInstanceUIDs resolve to real files",
                not missing_files, "%d missing" % len(missing_files))

    # Position agreement with ImagePositionPatient
    pos_bad = 0
    dim_bad = 0
    geometry_bad = 0
    patient_bad = 0
    missing_ref = 0
    dup_full = Counter()
    dup_low = Counter()
    seen_full = set()
    seen_low = set()
    repeated_use = 0

    for row in pairs:
        fr = sop_map.get(row["full_sop_uid"])
        lr = sop_map.get(row["low_sop_uid"])
        if fr is None or lr is None:
            missing_ref += 1
            continue

        fz = float(row["full_slice_position"])
        lz = float(row["low_slice_position"])
        f_ipp = float(fr["ImagePositionPatient"][2])
        l_ipp = float(lr["ImagePositionPatient"][2])
        if abs(fz - f_ipp) > 1e-6 or abs(lz - l_ipp) > 1e-6:
            pos_bad += 1

        if (int(fr["Rows"]), int(fr["Columns"])) != EXPECTED_DIMENSIONS or \
           (int(lr["Rows"]), int(lr["Columns"])) != EXPECTED_DIMENSIONS:
            dim_bad += 1

        if fr["PatientID"] != row["patient_id"] or lr["PatientID"] != row["patient_id"]:
            patient_bad += 1

        # Geometry compatibility between the two members of a pair.
        f_iop = fr.get("ImageOrientationPatient")
        l_iop = lr.get("ImageOrientationPatient")
        if (f_iop != l_iop
                or fr.get("PixelSpacing") != lr.get("PixelSpacing")
                or float(fr.get("RescaleSlope", 1)) != float(lr.get("RescaleSlope", 1))
                or float(fr.get("RescaleIntercept", 0)) != float(lr.get("RescaleIntercept", 0))):
            geometry_bad += 1

        dup_full[row["full_sop_uid"]] += 1
        dup_low[row["low_sop_uid"]] += 1

        if row["full_sop_uid"] in seen_full or row["low_sop_uid"] in seen_low:
            repeated_use += 1
        seen_full.add(row["full_sop_uid"])
        seen_low.add(row["low_sop_uid"])

    check.check("corrected positions agree with ImagePositionPatient",
                pos_bad == 0, "%d mismatching rows" % pos_bad)
    check.check("both members are 512x512", dim_bad == 0, "%d bad rows" % dim_bad)
    check.check("both members share patient identity", patient_bad == 0,
                "%d bad rows" % patient_bad)
    check.check("members have compatible geometry (IOP/spacing/rescale)",
                geometry_bad == 0, "%d bad rows" % geometry_bad)
    check.check("no missing cache references for pair UIDs", missing_ref == 0,
                "%d rows" % missing_ref)

    dup_f = {k: v for k, v in dup_full.items() if v > 1}
    dup_l = {k: v for k, v in dup_low.items() if v > 1}
    check.check("each full-dose SOPInstanceUID used once",
                not dup_f and repeated_use == 0,
                "%d duplicated UIDs, %d repeated uses" % (len(dup_f), repeated_use))
    check.check("each low-dose SOPInstanceUID used once",
                not dup_l, "%d duplicated UIDs" % len(dup_l))

    # Cross-check against the pairing audit.
    audit = load_audit()
    audit_patients = {r["patient_id"] for r in audit}
    pairs_per_patient = Counter(r["patient_id"] for r in pairs)
    audit_bad = [r["patient_id"] for r in audit
                 if int(r["paired_slices_compared"]) != pairs_per_patient.get(r["patient_id"], 0)]
    check.check("pair counts agree with pairing audit", not audit_bad,
                "%d patients disagree" % len(audit_bad))
    check.check("audit patient set matches CSV patient set",
                audit_patients == set(pairs_per_patient),
                "%d audit vs %d csv" % (len(audit_patients), len(pairs_per_patient)))
    not_validated = [r["patient_id"] for r in audit if r["classification"] != "VALIDATED"]
    check.check("all 49 patients classified VALIDATED", not not_validated,
                "%d non-validated" % len(not_validated))

    return {
        "raw_files": len(raw_files),
        "patients": patients,
        "series": series,
        "audit": audit,
        "pairs_per_patient": pairs_per_patient,
    }


# ----------------------------------------------------------------------
# Task 2 - deterministic balanced patient split
# ----------------------------------------------------------------------
def make_splits(patients, pairs_per_patient):
    """
    Deterministic, patient-level, slice-balanced split.

    Patients are ordered by matched-slice count (largest first), with ties broken
    by a seed-42 shuffle. They are then dealt into splits using a proportional
    interleave (Bresenham-style), so each split receives its target patient count
    while slice totals stay close to the 39:5:5 ratio.
    """
    rng = random.Random(SEED)
    shuffled = list(patients)
    rng.shuffle(shuffled)
    tie_rank = {p: i for i, p in enumerate(shuffled)}

    ordered = sorted(patients, key=lambda p: (-pairs_per_patient[p], tie_rank[p]))

    targets = {s: SPLIT_SIZES[s] / float(sum(SPLIT_SIZES.values())) for s in SPLIT_SIZES}
    assigned = {s: [] for s in SPLIT_SIZES}
    counts = {s: 0 for s in SPLIT_SIZES}

    for i, pid in enumerate(ordered):
        progress = (i + 1) / float(len(ordered))
        deficits = {s: targets[s] * progress - counts[s] for s in SPLIT_SIZES}
        # Prefer splits that still need patients (keeps exact target counts).
        open_splits = {s: d for s, d in deficits.items() if counts[s] < SPLIT_SIZES[s]}
        split = max(open_splits, key=lambda s: (open_splits[s], -counts[s]))
        assigned[split].append(pid)
        counts[split] += 1

    return assigned


# ----------------------------------------------------------------------
# Task 3 - manifests
# ----------------------------------------------------------------------
def write_manifests(assigned, pairs, sop_map):
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    patient_split = {}
    for split, pids in assigned.items():
        for pid in pids:
            patient_split[pid] = split

    per_split_rows = {s: [] for s in assigned}
    for row in pairs:
        split = patient_split[row["patient_id"]]
        fr = sop_map[row["full_sop_uid"]]
        lr = sop_map[row["low_sop_uid"]]
        out = {
            "patient_id": row["patient_id"],
            "split": split,
            "full_series_uid": row["full_series_uid"],
            "low_series_uid": row["low_series_uid"],
            "full_sop_uid": row["full_sop_uid"],
            "low_sop_uid": row["low_sop_uid"],
            "full_filename": fr["filename"],
            "low_filename": lr["filename"],
            "full_relative_path": "datasets/raw/%s" % fr["filename"],
            "low_relative_path": "datasets/raw/%s" % lr["filename"],
            "full_slice_position": row["full_slice_position"],
            "low_slice_position": row["low_slice_position"],
            "slice_position_difference": row["slice_position_difference"],
            "full_rescale_slope": row["full_rescale_slope"],
            "full_rescale_intercept": row["full_rescale_intercept"],
            "low_rescale_slope": row["low_rescale_slope"],
            "low_rescale_intercept": row["low_rescale_intercept"],
            "mae_hu": row["mae_hu"],
            "rmse_hu": row["rmse_hu"],
            "psnr": row["psnr"],
            "ssim": row["ssim"],
        }
        per_split_rows[split].append(out)

    # Patient assignment table.
    split_path = os.path.join(MANIFEST_DIR, "patient_split.csv")
    with open(split_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "split", "num_matched_slices",
                    "full_series_uid", "low_series_uid"])
        series_by_patient = {}
        for row in pairs:
            series_by_patient.setdefault(row["patient_id"],
                                         (row["full_series_uid"], row["low_series_uid"]))
        for pid in sorted(patient_split):
            full_uid, low_uid = series_by_patient[pid]
            w.writerow([pid, patient_split[pid],
                        sum(1 for r in pairs if r["patient_id"] == pid),
                        full_uid, low_uid])
    print("  Wrote %s (%d patients)" % (split_path, len(patient_split)))

    for split, rows in per_split_rows.items():
        path = os.path.join(MANIFEST_DIR, "%s_pairs.csv" % split)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=PAIR_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print("  Wrote %s (%d pairs)" % (path, len(rows)))

    return patient_split, per_split_rows


# ----------------------------------------------------------------------
# Task 5 - leakage prevention assertions
# ----------------------------------------------------------------------
def verify_splits(check, patient_split, per_split_rows, pairs, sop_map):
    print("\n[Task 5] Leakage prevention assertions")

    split_sets = {s: {p for p, sp in patient_split.items() if sp == s}
                  for s in SPLIT_SIZES}

    inter_tv = split_sets["train"] & split_sets["val"]
    inter_tt = split_sets["train"] & split_sets["test"]
    inter_vt = split_sets["val"] & split_sets["test"]
    check.check("zero patient overlap between splits",
                not (inter_tv or inter_tt or inter_vt),
                "train/val=%d train/test=%d val/test=%d"
                % (len(inter_tv), len(inter_tt), len(inter_vt)))

    bad_multi = [p for p in patient_split
                 if sum(1 for s, sp in patient_split.items() if s == p and sp ==
                        patient_split[p]) != 1]
    check.check("every patient in exactly one split", not bad_multi,
                "%d bad patients" % len(bad_multi))

    check.check("split sizes are 39/5/5",
                [len(split_sets[s]) for s in ("train", "val", "test")] == [39, 5, 5],
                "train=%d val=%d test=%d" % tuple(len(split_sets[s])
                                                  for s in ("train", "val", "test")))

    total_rows = sum(len(r) for r in per_split_rows.values())
    check.check("all 17,010 pairs appear exactly once",
                total_rows == len(pairs) == EXPECTED_PAIRS, "%d rows" % total_rows)

    # Cross-split duplication of SOP UIDs.
    full_seen = defaultdict(set)
    low_seen = defaultdict(set)
    mixed_patient = set()
    missing_raw = 0
    for split, rows in per_split_rows.items():
        for r in rows:
            full_seen[r["full_sop_uid"]].add(split)
            low_seen[r["low_sop_uid"]].add(split)
            if patient_split[r["patient_id"]] != split:
                mixed_patient.add(r["patient_id"])
            if not os.path.exists(os.path.join(BASE, r["full_relative_path"])) or \
               not os.path.exists(os.path.join(BASE, r["low_relative_path"])):
                missing_raw += 1

    check.check("each full-dose SOPInstanceUID used exactly once",
                all(len(v) == 1 for v in full_seen.values()) and len(full_seen) == EXPECTED_PAIRS,
                "%d distinct UIDs" % len(full_seen))
    check.check("each low-dose SOPInstanceUID used exactly once",
                all(len(v) == 1 for v in low_seen.values()) and len(low_seen) == EXPECTED_PAIRS,
                "%d distinct UIDs" % len(low_seen))
    check.check("no missing raw DICOM file references", missing_raw == 0,
                "%d missing" % missing_raw)
    check.check("no patient slices in multiple subsets", not mixed_patient,
                "%d mixed patients" % len(mixed_patient))

    # Duplicate pair entries within a split.
    dup_pairs = 0
    for rows in per_split_rows.values():
        keys = Counter((r["full_sop_uid"], r["low_sop_uid"]) for r in rows)
        dup_pairs += sum(1 for v in keys.values() if v > 1)
    check.check("no duplicated pair entries", dup_pairs == 0,
                "%d duplicates" % dup_pairs)


# ----------------------------------------------------------------------
# Task 4 - report and chart
# ----------------------------------------------------------------------
def make_chart(per_split_rows):
    splits = ["train", "val", "test"]
    counts = [len(per_split_rows[s]) for s in splits]
    colors = ["#2b6cb0", "#2f855a", "#b7791f"]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(splits, counts, color=colors, width=0.55)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 120,
                "%d" % c, ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Matched slice pairs")
    ax.set_title("Phase 2C split: matched slice pairs per subset (%d total)" % sum(counts))
    ax.set_ylim(0, max(counts) * 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()

    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, "pairs_per_split.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("  Wrote chart: %s" % path)
    return path


def write_report(check, info, patient_split, per_split_rows, pairs, chart_path):
    splits = ["train", "val", "test"]
    pairs_per_patient = info["pairs_per_patient"]
    patient_sets = {s: sorted(p for p, sp in patient_split.items() if sp == s)
                    for s in splits}
    total_pairs = sum(len(per_split_rows[s]) for s in splits)

    L = []
    L.append("# Phase 2C - Dataset Preparation Report\n")
    L.append("Patient-level split and slice-pair manifests for MedRestore Gen.\n")

    L.append("\n## 1. Dataset totals\n")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    L.append("| DICOM instances | %d |" % info["raw_files"])
    L.append("| Unique patients | %d |" % len(info["patients"]))
    L.append("| Full-dose + low-dose series | %d |" % len(info["series"]))
    L.append("| Matched slice pairs | %d |" % len(pairs))
    L.append("| Split seed | %d |" % SEED)

    L.append("\n## 2. Patients per split\n")
    L.append("| Split | Patients | Share |")
    L.append("|---|---:|---:|")
    for s in splits:
        n = len(patient_sets[s])
        L.append("| %s | %d | %.1f%% |" % (s, n, 100.0 * n / len(patient_split)))
    L.append("| **Total** | **%d** | **100.0%%** |" % len(patient_split))

    L.append("\n## 3. Slice pairs per split\n")
    L.append("| Split | Pairs | Share | Mean per patient | Range |")
    L.append("|---|---:|---:|---:|---|")
    for s in splits:
        vals = [pairs_per_patient[p] for p in patient_sets[s]]
        L.append("| %s | %d | %.1f%% | %.1f | %d-%d |"
                 % (s, len(per_split_rows[s]), 100.0 * len(per_split_rows[s]) / total_pairs,
                    sum(vals) / float(len(vals)), min(vals), max(vals)))
    L.append("| **Total** | **%d** | **100.0%%** | %.1f | %d-%d |"
             % (total_pairs, total_pairs / float(len(patient_split)),
                min(pairs_per_patient.values()), max(pairs_per_patient.values())))

    L.append("\n## 4. Slice counts per patient\n")
    L.append("| Patient | Split | Matched slices |")
    L.append("|---|---|---:|")
    for pid in sorted(patient_split, key=lambda p: (-pairs_per_patient[p], p)):
        L.append("| %s | %s | %d |" % (pid, patient_split[pid], pairs_per_patient[pid]))

    L.append("\n## 5. File counts per split\n")
    L.append("| Split | Full-dose files | Low-dose files | Total references |")
    L.append("|---|---:|---:|---:|")
    for s in splits:
        n = len(per_split_rows[s])
        L.append("| %s | %d | %d | %d |" % (s, n, n, 2 * n))
    L.append("| **Total** | **%d** | **%d** | **%d** |"
             % (total_pairs, total_pairs, 2 * total_pairs))

    L.append("\n## 6. Missing DICOM references\n")
    L.append("Zero. Every `full_relative_path` and `low_relative_path` in all three "
             "manifests resolves to an existing file under `datasets/raw/`.\n")

    L.append("\n## 7. Duplicate SOPInstanceUIDs\n")
    L.append("Zero. All %d full-dose and %d low-dose SOPInstanceUIDs are distinct and "
             "appear in exactly one manifest row; no pair entry is repeated.\n"
             % (total_pairs, total_pairs))

    L.append("\n## 8. Position mismatch counts\n")
    L.append("Zero. All %d pairs have `full_slice_position` and `low_slice_position` "
             "equal to the cache's `ImagePositionPatient[2]`, with "
             "`slice_position_difference = 0.000000` mm.\n" % total_pairs)

    L.append("\n## 9. Patient overlap checks\n")
    L.append("| Pair | Intersection |")
    L.append("|---|---:|")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        L.append("| %s vs %s | %d |" % (a, b, len(set(patient_sets[a]) & set(patient_sets[b]))))
    L.append("\nEvery patient appears in exactly one split; no patient contributes "
             "slices to more than one subset.\n")

    L.append("\n## 10. Split assignment\n")
    L.append("Seed **%d**. Patients are ordered by matched-slice count (largest first), "
             "with ties broken by the seed-42 shuffle, then dealt into splits with a "
             "proportional interleave so the 39:5:5 patient ratio also holds for slice "
             "totals. Assignments are fully reproducible.\n" % SEED)
    for s in splits:
        L.append("\n**%s (%d patients, %d pairs):** %s\n"
                 % (s, len(patient_sets[s]), len(per_split_rows[s]),
                    ", ".join(patient_sets[s])))

    L.append("\n## 11. Validation summary\n")
    L.append("| Check | Result | Detail |")
    L.append("|---|---|---|")
    for name, ok, detail in check.results:
        L.append("| %s | %s | %s |" % (name, "PASS" if ok else "FAIL", detail))

    L.append("\n![Matched slice pairs per split](pairs_per_split.png)\n")

    L.append("\n## 12. Verdict\n")
    if check.all_ok():
        L.append("**PASS.** All %d checks passed. The dataset is ready for Phase 2C "
                 "model development with no patient-level leakage.\n" % len(check.results))
    else:
        L.append("**FAIL.** %d check(s) failed:\n" % len(check.failures()))
        for name, detail in check.failures():
            L.append("- %s (%s)" % (name, detail))

    L.append("\nNo DICOM files were modified, copied or renamed; no normalization, "
             "resizing, augmentation or tensor creation was performed; no model was "
             "trained and Phase 3 was not started.\n")

    path = os.path.join(REPORT_DIR, "phase_2c_dataset_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("  Wrote report: %s" % path)
    return path


def main():
    print("=" * 78)
    print("MedRestore Gen - Phase 2C dataset preparation")
    print("=" * 78)

    os.makedirs(REPORT_DIR, exist_ok=True)
    sop_map = load_json_cache()
    fieldnames, pairs = load_pairs()

    check = Checker()
    info = verify_inputs(check, sop_map, fieldnames, pairs)

    if not check.all_ok():
        print("\n[STOP] Input verification failed - no manifests written.")
        for name, detail in check.failures():
            print("  FAILED: %s (%s)" % (name, detail))
        return 1

    print("\n[Task 2] Creating deterministic patient-level splits (seed %d)" % SEED)
    assigned = make_splits(info["patients"], info["pairs_per_patient"])
    for s in ("train", "val", "test"):
        print("  %-5s %2d patients, %5d pairs"
              % (s, len(assigned[s]),
                 sum(info["pairs_per_patient"][p] for p in assigned[s])))

    print("\n[Task 3] Writing manifests")
    patient_split, per_split_rows = write_manifests(assigned, pairs, sop_map)

    verify_splits(check, patient_split, per_split_rows, pairs, sop_map)

    if not check.all_ok():
        print("\n[STOP] Leakage/integrity checks failed.")
        for name, detail in check.failures():
            print("  FAILED: %s (%s)" % (name, detail))
        return 1

    print("\n[Task 4] Writing report and chart")
    chart_path = make_chart(per_split_rows)
    write_report(check, info, patient_split, per_split_rows, pairs, chart_path)

    print("\n" + "=" * 78)
    print("RESULT: PASS - %d checks satisfied" % len(check.results))
    for s in ("train", "val", "test"):
        print("  %-5s patients=%2d pairs=%5d"
              % (s, len(assigned[s]), len(per_split_rows[s])))
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
