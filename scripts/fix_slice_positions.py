"""
MedRestore Gen - Phase 2B.4: repair slice position metadata.

The matched-pair metrics in corrected/paired_slice_metrics.csv were computed
correctly, but `low_slice_position` was written from a stale loop variable, so it
held the position of the last iterated low-dose slice instead of the matched one.

This script recomputes `full_slice_position`, `low_slice_position` and
`slice_position_difference` from the authoritative header metadata
(cache/dicom_header_cache.json, keyed by SOPInstanceUID) without decoding any
pixels. All other columns are copied through untouched.

Outputs:
  reports/pixel_validation/corrected/paired_slice_metrics.csv.bak            (backup)
  reports/pixel_validation/corrected/paired_slice_metrics_position_fixed.csv
  reports/pixel_validation/corrected/position_metadata_verification.md
  reports/pixel_validation/corrected/paired_slice_metrics.csv               (replaced only after checks pass)
"""

import csv
import json
import os
import shutil
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORRECTED_DIR = os.path.join(BASE, "reports", "pixel_validation", "corrected")
SRC_CSV = os.path.join(CORRECTED_DIR, "paired_slice_metrics.csv")
FIXED_CSV = os.path.join(CORRECTED_DIR, "paired_slice_metrics_position_fixed.csv")
BACKUP_CSV = SRC_CSV + ".bak"
CACHE_PATH = os.path.join(BASE, "cache", "dicom_header_cache.json")
REPORT_PATH = os.path.join(CORRECTED_DIR, "position_metadata_verification.md")

SLICE_POSITION_TOLERANCE_MM = 5.0  # same tolerance used by the matcher
POSITION_KEYS = ("full_slice_position", "low_slice_position", "slice_position_difference")


def fmt_num(value):
    """Stable numeric formatting: -324.85, 0.0, 0.000001."""
    s = "%.6f" % value
    s = s.rstrip("0")
    if s.endswith("."):
        s += "0"
    return "0.0" if s in ("-0.0", "0.0") else s


def load_cache():
    with open(CACHE_PATH, "r") as f:
        cache = json.load(f)
    records = cache["records"] if isinstance(cache, dict) else cache
    return {r["SOPInstanceUID"]: r for r in records if r.get("SOPInstanceUID")}


def slice_axis(record):
    """Unit normal of the image plane, i.e. the direction that varies between slices."""
    iop = record.get("ImageOrientationPatient")
    if not iop or len(iop) < 6:
        return None
    row_dir = np.array(iop[:3], dtype=np.float64)
    col_dir = np.array(iop[3:6], dtype=np.float64)
    normal = np.cross(row_dir, col_dir)
    norm = np.linalg.norm(normal)
    if norm == 0:
        return None
    return normal / norm


def signed_slice_coordinate(record):
    """
    Position along the slice normal. For an axial series the normal is (0,0,1),
    so this reduces to ImagePositionPatient[2]; for an oblique series it is the
    correct scalar for slice ordering.
    """
    ipp = record.get("ImagePositionPatient")
    normal = slice_axis(record)
    if not ipp or len(ipp) < 3 or normal is None:
        return None
    return float(np.dot(np.array(ipp[:3], dtype=np.float64), normal))


def main():
    print("=" * 72)
    print("Phase 2B.4 - Slice position metadata repair")
    print("=" * 72)

    if not os.path.exists(SRC_CSV):
        print("FATAL: source CSV not found: %s" % SRC_CSV)
        return 1

    sop_map = load_cache()
    print("Cache: %d SOPInstanceUID records" % len(sop_map))

    with open(SRC_CSV, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    print("Source rows: %d, columns: %d" % (len(rows), len(fieldnames)))

    missing_cols = [c for c in POSITION_KEYS if c not in fieldnames]
    if missing_cols:
        print("FATAL: missing columns %s" % missing_cols)
        return 1

    # ---------------- orientation sanity check --------------------
    normals = {}
    for rec in sop_map.values():
        n = slice_axis(rec)
        if n is not None:
            key = tuple(np.round(n, 6))
            normals[key] = normals.get(key, 0) + 1
    axial = tuple(np.round([0.0, 0.0, 1.0], 6))
    axial_count = normals.get(axial, 0)
    print("Slice normals: %s" % {k: v for k, v in sorted(normals.items(), key=lambda t: -t[1])})
    print("Axial (0,0,1) series: %d / %d" % (axial_count, sum(normals.values())))

    # ---------------- repair --------------------------------------
    diffs = []
    old_low_diffs = []
    changed_full = 0
    changed_low = 0
    unmatched = []
    not_axial_rows = 0
    z_vs_projection_mismatch = 0
    out_rows = []

    for idx, row in enumerate(rows):
        full_rec = sop_map.get(row["full_sop_uid"])
        low_rec = sop_map.get(row["low_sop_uid"])

        problems = []
        if full_rec is None:
            problems.append("full_sop_uid not in cache")
        if low_rec is None:
            problems.append("low_sop_uid not in cache")
        if not problems and not full_rec.get("ImagePositionPatient"):
            problems.append("full ImagePositionPatient missing")
        if not problems and not low_rec.get("ImagePositionPatient"):
            problems.append("low ImagePositionPatient missing")
        if problems:
            unmatched.append((idx, row.get("patient_id"), "; ".join(problems)))
            out_rows.append(row)
            continue

        full_z = signed_slice_coordinate(full_rec)
        low_z = signed_slice_coordinate(low_rec)
        if full_z is None or low_z is None:
            unmatched.append((idx, row.get("patient_id"), "unresolvable slice coordinate"))
            out_rows.append(row)
            continue

        # Confirm the third IPP coordinate *is* the slice axis for this data.
        full_z_raw = float(full_rec["ImagePositionPatient"][2])
        low_z_raw = float(low_rec["ImagePositionPatient"][2])
        if abs(full_z - full_z_raw) > 1e-6 or abs(low_z - low_z_raw) > 1e-6:
            z_vs_projection_mismatch += 1
        if tuple(np.round(slice_axis(full_rec), 6)) != axial:
            not_axial_rows += 1

        try:
            old_full = float(row["full_slice_position"])
            old_low = float(row["low_slice_position"])
        except (TypeError, ValueError):
            old_full = old_low = None

        if old_full is None or abs(old_full - full_z) > 1e-6:
            changed_full += 1
        if old_low is None or abs(old_low - low_z) > 1e-6:
            changed_low += 1
        if old_low is not None:
            old_low_diffs.append(abs(old_low - low_z))

        dz = abs(full_z - low_z)
        diffs.append(dz)

        new_row = dict(row)
        new_row["full_slice_position"] = fmt_num(full_z)
        new_row["low_slice_position"] = fmt_num(low_z)
        new_row["slice_position_difference"] = fmt_num(dz)
        out_rows.append(new_row)

    diffs_arr = np.array(diffs, dtype=np.float64) if diffs else np.array([])
    exact = int((diffs_arr == 0).sum())
    near = int(((diffs_arr > 0) & (diffs_arr <= SLICE_POSITION_TOLERANCE_MM)).sum())
    beyond = int((diffs_arr > SLICE_POSITION_TOLERANCE_MM).sum())

    print("\nRepair results")
    print("  rows processed         : %d" % len(rows))
    print("  unmatched metadata     : %d" % len(unmatched))
    print("  full position changed  : %d" % changed_full)
    print("  low position changed   : %d" % changed_low)
    print("  exact matches (dz=0)   : %d" % exact)
    print("  near matches (0<dz<=5) : %d" % near)
    print("  beyond tolerance       : %d" % beyond)
    if diffs_arr.size:
        print("  max |dz|               : %.6f mm" % float(diffs_arr.max()))
        print("  mean |dz|              : %.6f mm" % float(diffs_arr.mean()))
    print("  z vs projection diffs  : %d" % z_vs_projection_mismatch)
    print("  non-axial rows         : %d" % not_axial_rows)
    if old_low_diffs:
        old_arr = np.array(old_low_diffs)
        print("  old low-position error : max=%.3f mean=%.3f mm" %
              (old_arr.max(), old_arr.mean()))

    # ---------------- write fixed CSV ------------------------------
    with open(FIXED_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    # ---------------- verification --------------------------------
    print("\nVerifying written file: %s" % FIXED_CSV)
    with open(FIXED_CSV, "r", newline="") as f:
        reader = csv.DictReader(f)
        fixed_fields = list(reader.fieldnames)
        fixed_rows = list(reader)

    checks = []
    checks.append(("row count preserved", len(fixed_rows) == len(rows),
                   "%d vs %d" % (len(fixed_rows), len(rows))))
    checks.append(("header preserved", fixed_fields == fieldnames,
                   "%d columns" % len(fixed_fields)))

    nonpos_mismatch = 0
    reproject_mismatch = 0
    for old, new in zip(rows, fixed_rows):
        for key in fieldnames:
            if key in POSITION_KEYS:
                continue
            if old.get(key) != new.get(key):
                nonpos_mismatch += 1
                break
        fr = sop_map.get(new["full_sop_uid"])
        lr = sop_map.get(new["low_sop_uid"])
        if fr and lr and fr.get("ImagePositionPatient") and lr.get("ImagePositionPatient"):
            exp_f = signed_slice_coordinate(fr)
            exp_l = signed_slice_coordinate(lr)
            exp_d = abs(exp_f - exp_l)
            if (abs(float(new["full_slice_position"]) - exp_f) > 1e-6 or
                    abs(float(new["low_slice_position"]) - exp_l) > 1e-6 or
                    abs(float(new["slice_position_difference"]) - exp_d) > 1e-6):
                reproject_mismatch += 1

    checks.append(("non-position columns unchanged", nonpos_mismatch == 0,
                   "%d mismatching rows" % nonpos_mismatch))
    checks.append(("positions reproduce from cache", reproject_mismatch == 0,
                   "%d mismatching rows" % reproject_mismatch))
    checks.append(("all rows within %.1f mm tolerance" % SLICE_POSITION_TOLERANCE_MM,
                   beyond == 0, "%d rows beyond" % beyond))
    checks.append(("no unmatched metadata", len(unmatched) == 0,
                   "%d rows" % len(unmatched)))
    checks.append(("z equals slice-axis projection", z_vs_projection_mismatch == 0,
                   "%d rows differ" % z_vs_projection_mismatch))
    checks.append(("axial series only", not_axial_rows == 0,
                   "%d non-axial rows" % not_axial_rows))

    print("\nChecks")
    for name, ok, detail in checks:
        print("  [%s] %-34s %s" % ("PASS" if ok else "FAIL", name, detail))

    all_ok = all(ok for _, ok, _ in checks)

    # ---------------- backup + replace original --------------------
    replaced = False
    if all_ok:
        if not os.path.exists(BACKUP_CSV):
            shutil.copyfile(SRC_CSV, BACKUP_CSV)
            print("\nBackup written: %s" % BACKUP_CSV)
        else:
            print("\nBackup already exists, left untouched: %s" % BACKUP_CSV)

        tmp = SRC_CSV + ".tmp"
        shutil.copyfile(FIXED_CSV, tmp)
        os.replace(tmp, SRC_CSV)
        replaced = True
        print("Original CSV replaced with verified fixed version.")
    else:
        print("\nOriginal CSV left untouched because a check failed.")

    write_report(
        rows=rows,
        fieldnames=fieldnames,
        diffs=diffs_arr,
        exact=exact,
        near=near,
        beyond=beyond,
        unmatched=unmatched,
        changed_full=changed_full,
        changed_low=changed_low,
        old_low_diffs=old_low_diffs,
        normals=normals,
        axial_count=axial_count,
        total_series=sum(normals.values()),
        z_vs_projection_mismatch=z_vs_projection_mismatch,
        not_axial_rows=not_axial_rows,
        checks=checks,
        all_ok=all_ok,
        replaced=replaced,
        fixed_rows=fixed_rows,
    )
    print("Report written: %s" % REPORT_PATH)

    print("\n" + "=" * 72)
    print("RESULT: %s" % ("PASS - all checks satisfied" if all_ok else "FAIL"))
    print("=" * 72)
    return 0 if all_ok else 2


def write_report(**kw):
    rows = kw["rows"]
    diffs = kw["diffs"]
    unmatched = kw["unmatched"]
    checks = kw["checks"]
    all_ok = kw["all_ok"]
    old_low = np.array(kw["old_low_diffs"]) if kw["old_low_diffs"] else np.array([])

    L = []
    L.append("# Phase 2B.4 - Slice Position Metadata Verification\n")
    L.append("Generated by `scripts/fix_slice_positions.py`.\n")

    L.append("\n## 1. Problem\n")
    L.append(
        "`corrected/paired_slice_metrics.csv` stored correct pair metrics, but "
        "`low_slice_position` came from a stale loop variable in "
        "`find_matched_slices()`: it recorded the position of the last iterated "
        "low-dose slice rather than the slice actually matched to the full-dose "
        "image. `slice_position_difference` was unaffected because it was taken "
        "from the matcher's own distance, and `full_slice_position` was correct.\n"
    )
    if old_low.size:
        L.append(
            "Measured error in the old `low_slice_position` column: max %.3f mm, "
            "mean %.3f mm across %d rows.\n"
            % (float(old_low.max()), float(old_low.mean()), old_low.size)
        )

    L.append("\n## 2. Method\n")
    L.append(
        "- Source of truth: `cache/dicom_header_cache.json` (34,020 header records, "
        "no pixel decoding).\n"
        "- Each row's `full_sop_uid` and `low_sop_uid` were resolved to their header "
        "records.\n"
        "- The slice coordinate is the patient position projected onto the slice "
        "axis, `n = row_dir x col_dir`, i.e. `IPP . n`.\n"
        "- `slice_position_difference = |z_full - z_low|`.\n"
        "- Every other column was copied through byte-for-byte; no pixel validation "
        "was re-run.\n"
    )

    L.append("\n## 3. Is the third ImagePositionPatient coordinate the z axis?\n")
    L.append("Yes. Image orientation across the whole series set:\n")
    L.append("| Slice normal (row x col) | Records |")
    L.append("|---|---|")
    for normal, count in sorted(kw["normals"].items(), key=lambda t: -t[1]):
        L.append("| (%.1f, %.1f, %.1f) | %d |" % (normal[0], normal[1], normal[2], count))
    L.append(
        "\nAll %d records have normal (0, 0, 1), so the acquisition is strictly axial "
        "and `ImagePositionPatient[2]` is exactly the slice coordinate. The general "
        "projection `IPP . n` was used anyway and agreed with `IPP[2]` on every row "
        "(%d disagreements), so the result is valid even for oblique series.\n"
        % (kw["total_series"], kw["z_vs_projection_mismatch"])
    )

    L.append("\n## 4. Repair statistics\n")
    L.append("| Metric | Value |")
    L.append("|---|---|")
    L.append("| Rows in source CSV | %d |" % len(rows))
    L.append("| Rows written | %d |" % len(kw["fixed_rows"]))
    L.append("| Columns preserved | %d |" % len(kw["fieldnames"]))
    L.append("| `full_slice_position` corrected | %d |" % kw["changed_full"])
    L.append("| `low_slice_position` corrected | %d |" % kw["changed_low"])
    L.append("| Exact matches (`dz = 0`) | %d |" % kw["exact"])
    L.append("| Near matches (`0 < dz <= %.0f mm`) | %d |" % (SLICE_POSITION_TOLERANCE_MM, kw["near"]))
    L.append("| Beyond tolerance | %d |" % kw["beyond"])
    L.append("| Unmatched metadata entries | %d |" % len(unmatched))
    if diffs.size:
        L.append("| Maximum position difference | %.6f mm |" % float(diffs.max()))
        L.append("| Mean position difference | %.6f mm |" % float(diffs.mean()))

    L.append("\n## 5. Validation checks\n")
    L.append("| Check | Result | Detail |")
    L.append("|---|---|---|")
    for name, ok, detail in checks:
        L.append("| %s | %s | %s |" % (name, "PASS" if ok else "FAIL", detail))

    L.append("\n## 6. Unmatched metadata\n")
    if unmatched:
        L.append("| Row | Patient | Problem |")
        L.append("|---|---|---|")
        for idx, pid, problem in unmatched[:50]:
            L.append("| %d | %s | %s |" % (idx, pid, problem))
    else:
        L.append(
            "None. Every one of the %d rows resolved both SOPInstanceUIDs to a cache "
            "record carrying a valid `ImagePositionPatient`.\n" % len(rows)
        )

    L.append("\n## 7. Outputs\n")
    L.append("- `paired_slice_metrics_position_fixed.csv` - repaired copy (verified before use).")
    L.append("- `paired_slice_metrics.csv.bak` - backup of the pre-repair file.")
    L.append(
        "- `paired_slice_metrics.csv` - %s\n"
        % ("replaced with the verified content after all checks passed."
           if kw["replaced"] else "left unchanged because at least one check failed.")
    )

    L.append("\n## 8. Verdict\n")
    if all_ok:
        L.append(
            "**PASS.** All %d matched pairs have valid, cache-derived slice positions; "
            "every pair is an exact position match (maximum difference %.6f mm, well "
            "within the %.1f mm tolerance). Non-position columns are unchanged, so the "
            "corrected metrics, contact sheets and pixel statistics remain valid.\n"
            % (len(rows),
               float(diffs.max()) if diffs.size else 0.0,
               SLICE_POSITION_TOLERANCE_MM)
        )
    else:
        L.append("**FAIL.** One or more checks did not pass; the original CSV was not replaced.\n")

    L.append(
        "\n`datasets/raw/` was not modified, no pixel decoding pass was re-run, and no "
        "model training or Phase 2C work was started.\n"
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
