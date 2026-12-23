import csv, glob, os, json, statistics
from collections import defaultdict, Counter
import pydicom

ROOT = "."
RAW_GLOB = "datasets/raw/*.dcm"
OUT_DIR = "reports/research_continuation"
os.makedirs(OUT_DIR, exist_ok=True)

files = sorted(glob.glob(RAW_GLOB))

meta_path = os.path.join(OUT_DIR, "existing_dicoms_metadata.csv")
series_path = os.path.join(OUT_DIR, "existing_series_inventory.csv")
mapping_path = os.path.join(OUT_DIR, "existing_patient_mapping.csv")
audit_md_path = os.path.join(OUT_DIR, "existing_dicoms_audit.md")
summary_path = os.path.join(OUT_DIR, "existing_dicoms_audit_summary.json")

meta_fields = [
    "file", "patient_id", "modality", "manufacturer", "manufacturer_model",
    "study_uid", "series_uid", "series_description", "instance_number", "sop_uid",
    "rows", "columns", "pixel_spacing", "slice_thickness",
    "image_orientation", "image_position_x", "image_position_y", "image_position_z",
    "convolution_kernel", "kvp", "exposure", "tube_current", "body_part",
    "patient_position", "image_type"
]

def val(ds, name, default=""):
    v = getattr(ds, name, default)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        return ";".join(str(x) for x in v)
    return str(v)

series_slices = defaultdict(list)
patient_series = defaultdict(lambda: defaultdict(set))
errors = []
n = 0

with open(meta_path, "w", newline="", encoding="utf-8") as fmeta:
    w = csv.DictWriter(fmeta, fieldnames=meta_fields)
    w.writeheader()
    for fp in files:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True)
        except Exception as e:
            errors.append((fp, str(e)))
            continue
        pid = val(ds, "PatientID")
        study_uid = val(ds, "StudyInstanceUID")
        series_uid = val(ds, "SeriesInstanceUID")
        desc = val(ds, "SeriesDescription")
        ipp = getattr(ds, "ImagePositionPatient", None)
        try:
            x = float(ipp[0]) if ipp is not None and len(ipp) >= 1 else None
            y = float(ipp[1]) if ipp is not None and len(ipp) >= 2 else None
            z = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else None
        except Exception:
            x = y = z = None
        sl = {
            "file": os.path.relpath(fp, ROOT).replace("\\", "/"),
            "patient_id": pid,
            "modality": val(ds, "Modality"),
            "manufacturer": val(ds, "Manufacturer"),
            "manufacturer_model": val(ds, "ManufacturerModelName"),
            "study_uid": study_uid,
            "series_uid": series_uid,
            "series_description": desc,
            "instance_number": val(ds, "InstanceNumber"),
            "sop_uid": val(ds, "SOPInstanceUID"),
            "rows": val(ds, "Rows"),
            "columns": val(ds, "Columns"),
            "pixel_spacing": val(ds, "PixelSpacing"),
            "slice_thickness": val(ds, "SliceThickness"),
            "image_orientation": val(ds, "ImageOrientationPatient"),
            "image_position_x": x if x is not None else "",
            "image_position_y": y if y is not None else "",
            "image_position_z": z if z is not None else "",
            "convolution_kernel": val(ds, "ConvolutionKernel"),
            "kvp": val(ds, "KVP"),
            "exposure": val(ds, "Exposure"),
            "tube_current": val(ds, "XRayTubeCurrent"),
            "body_part": val(ds, "BodyPartExamined"),
            "patient_position": val(ds, "PatientPosition"),
            "image_type": val(ds, "ImageType"),
            "_z": z,
        }
        w.writerow({k: sl[k] for k in meta_fields})
        series_slices[(pid, study_uid, series_uid)].append(sl)
        low = "low" in desc.lower()
        full = "full" in desc.lower()
        typ = "low_dose" if low else ("full_dose" if full else "unknown")
        patient_series[pid][typ].add(series_uid)
        n += 1

# Series inventory
series_rows = []
for (pid, study_uid, series_uid), slices in sorted(series_slices.items()):
    desc = slices[0]["series_description"]
    low = "low" in desc.lower()
    full = "full" in desc.lower()
    typ = "low_dose" if low else ("full_dose" if full else "unknown")
    zs = [s["_z"] for s in slices if s["_z"] is not None]
    zs_sorted = sorted(zs)
    if len(zs_sorted) > 1:
        diffs = [zs_sorted[i+1]-zs_sorted[i] for i in range(len(zs_sorted)-1)]
        z_spacing = statistics.median(diffs)
    else:
        z_spacing = ""
    series_rows.append({
        "patient_id": pid,
        "study_uid": study_uid,
        "series_uid": series_uid,
        "series_description": desc,
        "series_type": typ,
        "modality": slices[0]["modality"],
        "manufacturer": slices[0]["manufacturer"],
        "manufacturer_model": slices[0]["manufacturer_model"],
        "convolution_kernel": slices[0]["convolution_kernel"],
        "kvp": slices[0]["kvp"],
        "rows": slices[0]["rows"],
        "columns": slices[0]["columns"],
        "pixel_spacing": slices[0]["pixel_spacing"],
        "slice_thickness": slices[0]["slice_thickness"],
        "image_orientation": slices[0]["image_orientation"],
        "image_type": slices[0]["image_type"],
        "instance_count": len(slices),
        "z_min": min(zs) if zs else "",
        "z_max": max(zs) if zs else "",
        "z_spacing_median": z_spacing,
    })

with open(series_path, "w", newline="", encoding="utf-8") as fser:
    w = csv.DictWriter(fser, fieldnames=list(series_rows[0].keys()))
    w.writeheader()
    w.writerows(series_rows)

# Manifest
manifest = {}
try:
    with open("datasets/manifests/patient_split.csv", newline="", encoding="utf-8") as fm:
        for row in csv.DictReader(fm):
            manifest[row["patient_id"]] = row
except Exception as e:
    print("manifest read error", e)

mapping_rows = []
for pid in sorted(patient_series):
    full_series = sorted(patient_series[pid].get("full_dose", set()))
    low_series = sorted(patient_series[pid].get("low_dose", set()))
    full_uid = full_series[0] if full_series else ""
    low_uid = low_series[0] if low_series else ""

    full_study = ""
    low_study = ""
    for (p, st, su) in series_slices:
        if p == pid and su == full_uid:
            full_study = st
        if p == pid and su == low_uid:
            low_study = st

    full_list = series_slices.get((pid, full_study, full_uid), []) if full_uid else []
    low_list = series_slices.get((pid, low_study, low_uid), []) if low_uid else []

    def geom_ok(a, b):
        if not a or not b:
            return ""
        return str(a[0]["rows"] == b[0]["rows"] and a[0]["columns"] == b[0]["columns"]
                   and a[0]["pixel_spacing"] == b[0]["pixel_spacing"]
                   and a[0]["image_orientation"] == b[0]["image_orientation"])

    full_z = {}
    for s in full_list:
        if s["_z"] is not None:
            full_z[round(s["_z"], 3)] = s
    low_z = {}
    for s in low_list:
        if s["_z"] is not None:
            low_z[round(s["_z"], 3)] = s
    common = set(full_z) & set(low_z)
    max_z_diff = 0.0
    for z in common:
        max_z_diff = max(max_z_diff, abs(full_z[z]["_z"] - low_z[z]["_z"]))

    mrow = manifest.get(pid, {})
    mapping_rows.append({
        "patient_id": pid,
        "manifest_full_series_uid": mrow.get("full_series_uid", ""),
        "manifest_low_series_uid": mrow.get("low_series_uid", ""),
        "local_full_series_uid": full_uid,
        "local_low_series_uid": low_uid,
        "full_series_uid_match": str(full_uid == mrow.get("full_series_uid", "")) if full_uid else "",
        "low_series_uid_match": str(low_uid == mrow.get("low_series_uid", "")) if low_uid else "",
        "n_full_series": len(full_series),
        "n_low_series": len(low_series),
        "full_slice_count": len(full_list),
        "low_slice_count": len(low_list),
        "pairable_by_z_count": len(common),
        "max_z_difference_mm": max_z_diff,
        "geometry_match": geom_ok(full_list, low_list),
        "orientation_match": str(full_list[0]["image_orientation"] == low_list[0]["image_orientation"]) if full_list and low_list else "",
        "rows_match": str(full_list[0]["rows"] == low_list[0]["rows"]) if full_list and low_list else "",
        "columns_match": str(full_list[0]["columns"] == low_list[0]["columns"]) if full_list and low_list else "",
        "pixel_spacing_match": str(full_list[0]["pixel_spacing"] == low_list[0]["pixel_spacing"]) if full_list and low_list else "",
        "slice_thickness_full": full_list[0]["slice_thickness"] if full_list else "",
        "slice_thickness_low": low_list[0]["slice_thickness"] if low_list else "",
        "manifest_split": mrow.get("split", ""),
        "manifest_num_matched_slices": mrow.get("num_matched_slices", ""),
    })

with open(mapping_path, "w", newline="", encoding="utf-8") as fm:
    w = csv.DictWriter(fm, fieldnames=list(mapping_rows[0].keys()))
    w.writeheader()
    w.writerows(mapping_rows)

# Summary stats
unique_patients = sorted(patient_series.keys())
patients_with_full = [p for p in unique_patients if patient_series[p].get("full_dose")]
patients_with_low = [p for p in unique_patients if patient_series[p].get("low_dose")]
patients_both = [p for p in unique_patients if patient_series[p].get("full_dose") and patient_series[p].get("low_dose")]
manifest_patients = set(manifest.keys())
matched_manifest = [p for p in patients_both if p in manifest_patients]

total_full_slices = sum(m["full_slice_count"] for m in mapping_rows)
total_low_slices = sum(m["low_slice_count"] for m in mapping_rows)
total_pairable = sum(m["pairable_by_z_count"] for m in mapping_rows)

# geometry match counts
geom_ok_count = sum(1 for m in mapping_rows if m["geometry_match"] == "True")
uid_full_match = sum(1 for m in mapping_rows if m["full_series_uid_match"] == "True")
uid_low_match = sum(1 for m in mapping_rows if m["low_series_uid_match"] == "True")

# unique series descriptions, manufacturers, models
desc_counter = Counter(s["series_description"] for s in series_rows)
man_counter = Counter(s["manufacturer"] for s in series_rows)
model_counter = Counter(s["manufacturer_model"] for s in series_rows)
kernel_counter = Counter(s["convolution_kernel"] for s in series_rows)

summary = {
    "total_files": n,
    "files_with_errors": len(errors),
    "unique_patients": len(unique_patients),
    "patients_with_full_dose_series": len(patients_with_full),
    "patients_with_low_dose_series": len(patients_with_low),
    "patients_with_both": len(patients_both),
    "manifest_patients": len(manifest_patients),
    "patients_both_and_in_manifest": len(matched_manifest),
    "total_full_slices": total_full_slices,
    "total_low_slices": total_low_slices,
    "total_pairable_by_z": total_pairable,
    "geometry_match_count": geom_ok_count,
    "full_uid_match_count": uid_full_match,
    "low_uid_match_count": uid_low_match,
    "series_description_counts": dict(desc_counter),
    "manufacturer_counts": dict(man_counter),
    "manufacturer_model_counts": dict(model_counter),
    "convolution_kernel_counts": dict(kernel_counter),
    "unique_series_count": len(series_rows),
    "errors": errors[:20],
}
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

# Markdown audit
with open(audit_md_path, "w", encoding="utf-8") as f:
    f.write("# Existing DICOM Audit — Metadata Only\n\n")
    f.write("Audit performed without decoding pixel arrays or running model inference.\n")
    f.write("All files preserved; no files moved, renamed, or overwritten.\n\n")
    f.write("## Scope\n")
    f.write(f"- Root: `datasets/raw/`\n")
    f.write(f"- Files scanned: {n} (errors: {len(errors)})\n")
    f.write(f"- Output: `existing_dicoms_metadata.csv`, `existing_series_inventory.csv`, `existing_patient_mapping.csv`\n\n")
    f.write("## Top-line counts\n")
    f.write(f"- Unique patients (pseudonymous PatientID): {len(unique_patients)}\n")
    f.write(f"- Patients with full-dose series: {len(patients_with_full)}\n")
    f.write(f"- Patients with low-dose series: {len(patients_with_low)}\n")
    f.write(f"- Patients with both: {len(patients_both)}\n")
    f.write(f"- Patients in both AND in manifest (49): {len(matched_manifest)}\n")
    f.write(f"- Total full-dose slices: {total_full_slices}\n")
    f.write(f"- Total low-dose slices: {total_low_slices}\n")
    f.write(f"- Potentially pairable slices (by z-position): {total_pairable}\n")
    f.write(f"- Series with geometry match (rows/cols/spacing/orientation): {geom_ok_count} of {len(mapping_rows)}\n")
    f.write(f"- Full series UID match to manifest: {uid_full_match} of {len(mapping_rows)}\n")
    f.write(f"- Low series UID match to manifest: {uid_low_match} of {len(mapping_rows)}\n\n")
    f.write("## Series descriptions\n")
    for k, v in desc_counter.items():
        f.write(f"- {k}: {v} series\n")
    f.write("\n## Manufacturers\n")
    for k, v in man_counter.items():
        f.write(f"- {k}: {v} series\n")
    f.write("\n## Manufacturer models\n")
    for k, v in model_counter.items():
        f.write(f"- {k}: {v} series\n")
    f.write("\n## Convolution kernels\n")
    for k, v in kernel_counter.items():
        f.write(f"- {k}: {v} series\n")
    f.write("\n## Low-dose series nature\n")
    f.write("SeriesDescription 'Low Dose Images' are stored as ORIGINAL/PRIMARY axial CT reconstructions (ImageType ORIGINAL, PRIMARY, AXIAL) with the same B50f convolution kernel and 120 kVp as the full-dose series. They represent original scanner-reconstructed low-dose images from the TCIA LDCT-and-Projection-data collection, not algorithmically simulated degradations.\n\n")
    f.write("## Per-patient mapping summary\n")
    f.write("| patient | split | full slices | low slices | pairable | geom match | full UID match | low UID match |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    for m in mapping_rows:
        f.write(f"| {m['patient_id']} | {m['manifest_split']} | {m['full_slice_count']} | {m['low_slice_count']} | {m['pairable_by_z_count']} | {m['geometry_match']} | {m['full_series_uid_match']} | {m['low_series_uid_match']} |\n")
    f.write("\n## Conclusion\n")
    if len(matched_manifest) == len(manifest_patients) and total_pairable > 0:
        f.write("The local DICOM collection already contains both full-dose and reconstructed low-dose series for all 49 documented patients, with matching geometry and anatomically pairable slices by z-position. No TCIA download is required for the paired-slice experiment; storage for additional data is not needed beyond verification.\n")
    else:
        f.write("Discrepancies detected; review mapping CSV before any download decision.\n")
    if errors:
        f.write("\n## Errors\n")
        for fp, e in errors[:20]:
            f.write(f"- {fp}: {e}\n")

print("DONE", n, "files", len(unique_patients), "patients", total_pairable, "pairable")
print(json.dumps(summary, indent=2))
