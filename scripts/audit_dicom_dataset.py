#!/usr/bin/env python3
"""
MedRestore Gen -- Phase 2A: DICOM Dataset Integrity and Metadata Audit

What this script does
---------------------
1. Verifies the project-local .venv, pydicom, PyTorch and CUDA availability.
2. Reconstructs what can be reconstructed from the s5cmd download manifest and
   (if present) the CSV metadata manifest.
3. Reads EVERY raw DICOM header with pydicom.dcmread(..., stop_before_pixels=True).
   PixelData is never decoded or loaded.
4. Groups files by PatientID + SeriesInstanceUID.
5. Identifies full-dose / low-dose series from the real DICOM SeriesDescription.
6. Validates every patient pair geometrically (rows/cols, PixelSpacing,
   ImageOrientationPatient, slice positions projected on the slice normal,
   slice counts, FrameOfReferenceUID, RescaleSlope/Intercept).
7. Writes CSV + Markdown reports.

Safety
------
- datasets/raw is opened read-only. Nothing is renamed, moved or deleted.
- Headers are read one file at a time; PixelData is never touched.
- UTF-8 everywhere.
- A header cache is kept OUTSIDE datasets/raw so re-runs are fast. The cache
  is metadata only (no pixel data, no DICOM copies). Delete it or pass
  --refresh to force a full re-inspection.

Honesty rules
-------------
- Anything that cannot be measured is reported as UNKNOWN, never guessed.
- Dose labels come from SeriesDescription, never from series ordering.

Usage
-----
    .venv/Scripts/python.exe scripts/audit_dicom_dataset.py            # use cache if valid
    .venv/Scripts/python.exe scripts/audit_dicom_dataset.py --refresh  # re-read all headers
"""

import os
import sys
import csv
import json
import math
import time
import logging
import subprocess
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.getenv("MEDRESTORE_ROOT", r"F:\MedRestore Gen project"))
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
REPORTS_DIR = PROJECT_ROOT / "reports" / "dataset_audit"
CACHE_DIR = PROJECT_ROOT / "cache"
CACHE_PATH = CACHE_DIR / "dicom_header_cache.json"

S5CMD_MANIFEST = PROJECT_ROOT / "manifest_20261108_081202_aws.s5cmd"
CSV_MANIFEST = PROJECT_ROOT / "manifest_20261108_080709.csv"

# Documented numerical tolerances (mm / mm per pixel / direction cosine units)
SLICE_POSITION_TOLERANCE_MM = 1.0
PIXEL_SPACING_TOLERANCE_MM = 0.01
ORIENTATION_TOLERANCE = 0.01
RESCALE_TOLERANCE = 0.01
# Above this fraction of paired slices beyond tolerance -> FAILED (else WARNING)
SLICE_MISMATCH_FRACTION_FAIL = 0.10

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("MedRestoreAudit")


# ---------------------------------------------------------------------------
# SMALL GEOMETRY HELPERS (pure python, no numpy dependency)
# ---------------------------------------------------------------------------
def _cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def slice_normal(orientation):
    """Unit normal to the image plane from ImageOrientationPatient (6 values)."""
    if not orientation or len(orientation) != 6:
        return None
    n = _cross(orientation[0:3], orientation[3:6])
    length = _norm(n)
    if length == 0:
        return None
    return [c / length for c in n]


def unique_sorted(values):
    out = []
    for v in values:
        if v not in out:
            out.append(v)
    return out


def fmt(x, nd=4):
    if x is None:
        return "UNKNOWN"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def join_floats(values, nd=6):
    return ";".join(f"{v:.{nd}f}".rstrip("0").rstrip(".") for v in values)


# ---------------------------------------------------------------------------
# PHASE 1 -- ENVIRONMENT
# ---------------------------------------------------------------------------
def verify_environment():
    logger.info("=" * 68)
    logger.info("PHASE 1: ENVIRONMENT VERIFICATION")
    logger.info("=" * 68)

    results = {}
    venv_path = PROJECT_ROOT / ".venv"
    results["venv_exists"] = venv_path.is_dir()
    logger.info(f".venv exists: {results['venv_exists']} ({venv_path})")

    python_exe = venv_path / "Scripts" / "python.exe"
    if venv_path.is_dir() and python_exe.exists():
        res = subprocess.run([str(python_exe), "--version"], capture_output=True, text=True)
        results["python_version"] = (res.stdout or res.stderr).strip()
        logger.info(f"Python: {results['python_version']}")

    try:
        import pydicom

        results["pydicom_version"] = pydicom.__version__
        logger.info(f"pydicom: {results['pydicom_version']}")
    except ImportError:
        logger.error("pydicom is missing from the active interpreter")
        results["pydicom_version"] = "NOT INSTALLED"

    try:
        import torch

        results["pytorch_version"] = torch.__version__
        results["cuda_available"] = torch.cuda.is_available()
        logger.info(f"PyTorch: {results['pytorch_version']}  CUDA: {results['cuda_available']}")
    except ImportError:
        results["pytorch_version"] = "NOT INSTALLED"
        results["cuda_available"] = "UNKNOWN"

    results["raw_dir_exists"] = RAW_DIR.is_dir()
    dcm_files = sorted(RAW_DIR.glob("*.dcm")) if results["raw_dir_exists"] else []
    results["dcm_file_count"] = len(dcm_files)
    logger.info(f"Raw DICOM dir exists: {results['raw_dir_exists']}  files: {len(dcm_files)}")

    return results


# ---------------------------------------------------------------------------
# PHASE 2 -- MANIFESTS
# ---------------------------------------------------------------------------
def parse_s5cmd_manifest(path):
    """
    s5cmd manifest lines look like:
        cp s3://idc-open-data/<crdc_series_uuid>/<instance_uuid>.dcm <target>
    or, for whole-series downloads:
        cp s3://idc-open-data/<crdc_series_uuid>/* .

    Returns a list of dicts (one per command) plus the set of series UUIDs.
    """
    logger.info("=" * 68)
    logger.info("PHASE 2A: PARSE S5CMD MANIFEST")
    logger.info("=" * 68)

    commands = []
    series_uuids = set()

    if not path.is_file():
        logger.warning(f"s5cmd manifest not found: {path}")
        return commands, series_uuids

    prefix = "cp s3://idc-open-data/"
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("#") or not line.startswith(prefix):
                continue
            rest = line[len(prefix):].strip()
            parts = rest.split(" ", 1)
            if len(parts) < 2:
                continue
            source, target = parts[0], parts[1].strip()
            series_uuid = source.split("/")[0]
            series_uuids.add(series_uuid)

            is_wildcard = source.endswith("/*") or source.endswith("/") or target in (".", "./")
            instance_uuid = ""
            if not is_wildcard:
                instance_uuid = os.path.splitext(os.path.basename(target))[0]

            commands.append(
                {
                    "line": line_no,
                    "crdc_series_uuid": series_uuid,
                    "source": source,
                    "target": target,
                    "instance_uuid": instance_uuid,
                    "wildcard": is_wildcard,
                }
            )

    wildcard = sum(1 for c in commands if c["wildcard"])
    logger.info(f"Manifest commands: {len(commands)}  unique series UUIDs: {len(series_uuids)}")
    logger.info(
        f"Per-file mappings available: {len(commands) - wildcard}  "
        f"whole-series (wildcard) commands: {wildcard}"
    )
    if wildcard:
        logger.warning(
            "Wildcard commands do NOT name individual objects, so downloaded filenames "
            "cannot be tied to a crdc_series_uuid from this manifest alone."
        )
    return commands, series_uuids


def parse_csv_manifest(path):
    """CSV metadata manifest with preamble lines before the real header row."""
    logger.info("=" * 68)
    logger.info("PHASE 2B: PARSE CSV MANIFEST")
    logger.info("=" * 68)

    if not path.is_file():
        logger.warning(f"CSV manifest not found at {path} -> patient/CSV cross-check = UNKNOWN")
        return None

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if "," in line and any(
            c in line for c in ("PatientID", "StudyInstanceUID", "SeriesInstanceUID")
        ):
            header_idx = i
            break
    if header_idx is None:
        logger.error("No CSV header row found")
        return None

    import csv as _csv

    rows = []
    for row in _csv.DictReader(lines[header_idx:], delimiter=","):
        rows.append({(k or "").strip(): (v or "").strip() for k, v in row.items()})
    logger.info(f"CSV rows: {len(rows)}  columns: {list(rows[0].keys()) if rows else []}")
    return rows


# ---------------------------------------------------------------------------
# PHASE 3 -- HEADER INSPECTION (with cache)
# ---------------------------------------------------------------------------
HEADER_FIELDS = (
    "PatientID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "SeriesDescription",
    "InstanceNumber",
    "Manufacturer",
    "Modality",
    "BodyPartExamined",
    "Rows",
    "Columns",
    "PixelSpacing",
    "SliceThickness",
    "RescaleSlope",
    "RescaleIntercept",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "FrameOfReferenceUID",
    "PhotometricInterpretation",
    "BitsAllocated",
    "PixelRepresentation",
)


def _coerce_floats(value):
    """Coerce a DICOM value to list[float].

    Accepts python lists/tuples and pydicom MultiValue/Sequence objects
    (MultiValue is iterable but is NOT a list/tuple instance).
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        return None
    if hasattr(value, "__iter__"):
        try:
            return [float(v) for v in value]
        except (TypeError, ValueError):
            return None
    try:
        return [float(value)]
    except (TypeError, ValueError):
        return None


def read_one_header(path):
    """Header-only read. Returns a flat, JSON-serialisable record."""
    import pydicom

    record = {"filename": path.name}
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception as exc:  # unreadable / not a DICOM
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    for field in HEADER_FIELDS:
        record[field] = getattr(ds, field, None)

    # Normalise list-like attributes so the cache round-trips cleanly.
    for field in ("PixelSpacing", "ImagePositionPatient", "ImageOrientationPatient"):
        record[field] = _coerce_floats(record.get(field))
    record["Rows"] = int(record["Rows"]) if record.get("Rows") is not None else None
    record["Columns"] = int(record["Columns"]) if record.get("Columns") is not None else None
    record["InstanceNumber"] = (
        int(record["InstanceNumber"]) if record.get("InstanceNumber") is not None else None
    )
    for field in ("RescaleSlope", "RescaleIntercept", "SliceThickness"):
        val = _coerce_floats(record.get(field))
        record[field] = val[0] if val else None
    return record


def read_all_headers(refresh=False):
    """Read every header, using a metadata cache when it is still valid."""
    logger.info("=" * 68)
    logger.info("PHASE 3: DICOM HEADER INSPECTION (stop_before_pixels=True)")
    logger.info("=" * 68)

    dcm_files = sorted(RAW_DIR.glob("*.dcm"))
    logger.info(f"DICOM files found: {len(dcm_files)}")

    if not refresh and CACHE_PATH.is_file():
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as fh:
                cached = json.load(fh)
            if cached.get("file_count") == len(dcm_files) and cached.get("records"):
                logger.info(f"Using header cache: {CACHE_PATH} ({len(cached['records'])} records)")
                return cached["records"]
            logger.info("Header cache is stale (file count changed) -> re-reading headers")
        except Exception as exc:
            logger.warning(f"Header cache unreadable ({exc}) -> re-reading headers")

    records = []
    started = time.time()
    for i, path in enumerate(dcm_files, 1):
        if i == 1 or i % 2000 == 0:
            pct = 100.0 * i / max(len(dcm_files), 1)
            elapsed = time.time() - started
            rate = i / elapsed if elapsed > 0 else 0
            logger.info(f"  header {i}/{len(dcm_files)} ({pct:5.1f}%)  {rate:.0f} files/s")
        records.append(read_one_header(path))

    elapsed = time.time() - started
    errors = sum(1 for r in records if "error" in r)
    logger.info(f"Inspection finished in {elapsed:.1f}s -- {len(records)} files, {errors} errors")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as fh:
            json.dump(
                {"file_count": len(dcm_files), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "records": records},
                fh,
            )
        logger.info(f"Header cache written: {CACHE_PATH}")
    except Exception as exc:
        logger.warning(f"Could not write header cache: {exc}")

    return records


def aggregate_series(records):
    """Group header records by SeriesInstanceUID."""
    series = {}
    for r in records:
        if "error" in r:
            continue
        uid = r.get("SeriesInstanceUID")
        if not uid:
            continue
        s = series.setdefault(
            uid,
            {
                "series_instance_uid": uid,
                "study_uid": r.get("StudyInstanceUID"),
                "patient_ids": set(),
                "descriptions": set(),
                "manufacturers": set(),
                "modalities": set(),
                "body_parts": set(),
                "rows": set(),
                "columns": set(),
                "pixel_spacings": set(),
                "slice_thicknesses": set(),
                "rescale_slopes": set(),
                "rescale_intercepts": set(),
                "frame_uids": set(),
                "sop_uids": [],
                "instance_numbers": [],
                "positions": [],
                "orientations": [],
                "files": [],
                "photometric": set(),
                "bits_allocated": set(),
                "pixel_representation": set(),
            },
        )
        if r.get("PatientID"):
            s["patient_ids"].add(r["PatientID"])
        if r.get("SeriesDescription"):
            s["descriptions"].add(r["SeriesDescription"])
        if r.get("Manufacturer"):
            s["manufacturers"].add(r["Manufacturer"])
        if r.get("Modality"):
            s["modalities"].add(r["Modality"])
        if r.get("BodyPartExamined"):
            s["body_parts"].add(r["BodyPartExamined"])
        if r.get("Rows") is not None:
            s["rows"].add(r["Rows"])
        if r.get("Columns") is not None:
            s["columns"].add(r["Columns"])
        if r.get("PixelSpacing"):
            s["pixel_spacings"].add(tuple(r["PixelSpacing"]))
        if r.get("SliceThickness") is not None:
            s["slice_thicknesses"].add(r["SliceThickness"])
        if r.get("RescaleSlope") is not None:
            s["rescale_slopes"].add(r["RescaleSlope"])
        if r.get("RescaleIntercept") is not None:
            s["rescale_intercepts"].add(r["RescaleIntercept"])
        if r.get("FrameOfReferenceUID"):
            s["frame_uids"].add(r["FrameOfReferenceUID"])
        if r.get("PhotometricInterpretation"):
            s["photometric"].add(r["PhotometricInterpretation"])
        if r.get("BitsAllocated") is not None:
            s["bits_allocated"].add(r["BitsAllocated"])
        if r.get("PixelRepresentation") is not None:
            s["pixel_representation"].add(r["PixelRepresentation"])
        if r.get("SOPInstanceUID"):
            s["sop_uids"].append(r["SOPInstanceUID"])
        if r.get("InstanceNumber") is not None:
            s["instance_numbers"].append(r["InstanceNumber"])
        if r.get("ImagePositionPatient"):
            s["positions"].append([float(v) for v in r["ImagePositionPatient"]])
        if r.get("ImageOrientationPatient"):
            s["orientations"].append([float(v) for v in r["ImageOrientationPatient"]])
        s["files"].append(r["filename"])

    logger.info(f"Series aggregated: {len(series)}")
    return series


def dose_label(description):
    if not description:
        return "UNKNOWN"
    lowered = description.lower()
    if "full dose" in lowered or "full-dose" in lowered:
        return "FULL_DOSE"
    if "low dose" in lowered or "low-dose" in lowered:
        return "LOW_DOSE"
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# PHASE 4 -- SERIES IDENTIFICATION
# ---------------------------------------------------------------------------
def summarise_series(series):
    logger.info("=" * 68)
    logger.info("PHASE 4: SERIES IDENTIFICATION")
    logger.info("=" * 68)

    summaries = []
    for uid, s in series.items():
        labels = {dose_label(d) for d in s["descriptions"]} if s["descriptions"] else {"UNKNOWN"}
        label = next(iter(labels)) if len(labels) == 1 else "CONFLICTING"

        unique_ps = sorted(s["pixel_spacings"])
        summarie = {
            "series_instance_uid": uid,
            "series_description": "; ".join(sorted(s["descriptions"])) or "UNKNOWN",
            "dose_label": label,
            "is_full_dose": label == "FULL_DOSE",
            "is_low_dose": label == "LOW_DOSE",
            "patient_ids": sorted(s["patient_ids"]),
            "manufacturer": "; ".join(sorted(s["manufacturers"])) or "UNKNOWN",
            "modality": "; ".join(sorted(s["modalities"])) or "UNKNOWN",
            "body_part_examined": "; ".join(sorted(s["body_parts"])) or "UNKNOWN",
            "file_count": len(s["files"]),
            "rows_values": sorted(s["rows"]),
            "columns_values": sorted(s["columns"]),
            "pixel_spacing_values": [list(p) for p in unique_ps],
            "slice_thickness_values": sorted(s["slice_thicknesses"]),
            "rescale_slopes": sorted(s["rescale_slopes"]),
            "rescale_intercepts": sorted(s["rescale_intercepts"]),
            "frame_uids": sorted(s["frame_uids"]),
            "instance_numbers": sorted(s["instance_numbers"]),
            "photometric": sorted(s["photometric"]),
            "bits_allocated": sorted(s["bits_allocated"]),
            "pixel_representation": sorted(s["pixel_representation"]),
            "n_positions": len(s["positions"]),
            "n_orientations": len(s["orientations"]),
            "positions": s["positions"],
            "orientations": s["orientations"],
            "expected_files_found": "UNKNOWN",
            "raw": s,
        }
        summaries.append(summarie)

    counts = defaultdict(int)
    for sm in summaries:
        counts[sm["dose_label"]] += 1
    logger.info(
        f"Series: {len(summaries)}  FULL_DOSE={counts['FULL_DOSE']}  "
        f"LOW_DOSE={counts['LOW_DOSE']}  UNKNOWN={counts['UNKNOWN']}  "
        f"CONFLICTING={counts['CONFLICTING']}"
    )
    return summaries


# ---------------------------------------------------------------------------
# PHASE 5 -- PAIR VALIDATION
# ---------------------------------------------------------------------------
def analyse_slice_positions(positions, orientations):
    """
    Sort slices geometrically along the slice normal (never by InstanceNumber).

    Returns dict with scalar positions along the normal, plus meta.
    """
    if not positions:
        return {"ok": False, "reason": "no ImagePositionPatient values"}

    normals = []
    for o in orientations:
        n = slice_normal(o)
        if n:
            normals.append(n)
    # All slices in a series should share one orientation; if not, flag it.
    orientation_variants = len(unique_sorted([tuple(round(v, 5) for v in o) for o in orientations]))

    normal = normals[0] if normals else None
    if normal is None:
        # Fall back to the z axis, but record that we had to.
        normal = [0.0, 0.0, 1.0]

    scalars = [_dot(p, normal) for p in positions]
    order = sorted(range(len(scalars)), key=lambda i: scalars[i])
    sorted_scalars = [scalars[i] for i in order]
    sorted_positions = [positions[i] for i in order]

    gaps = [sorted_scalars[i + 1] - sorted_scalars[i] for i in range(len(sorted_scalars) - 1)]
    return {
        "ok": True,
        "normal": normal,
        "scalars": sorted_scalars,
        "positions": sorted_positions,
        "orientation_variants": orientation_variants,
        "coverage_mm": sorted_scalars[-1] - sorted_scalars[0] if len(sorted_scalars) > 1 else 0.0,
        "gap_min": min(gaps) if gaps else None,
        "gap_max": max(gaps) if gaps else None,
        "n": len(sorted_scalars),
    }


def compare_pair_geometry(full_sm, low_sm):
    """Compare the two series of one patient. Returns a detail dict."""
    detail = {
        "rows_match": None,
        "columns_match": None,
        "pixel_spacing_match": None,
        "orientation_match": None,
        "frame_of_reference_match": None,
        "rescale_match": None,
        "paired_slices": 0,
        "within_tolerance": 0,
        "beyond_tolerance": 0,
        "max_inplane_mm": None,
        "max_normal_mm": None,
        "coverage_delta_mm": None,
        "orientation_variants_full": None,
        "orientation_variants_low": None,
        "slice_analysis_ok": False,
        "notes": [],
    }

    # --- rows / columns -------------------------------------------------
    if full_sm["rows_values"] and low_sm["rows_values"]:
        detail["rows_match"] = full_sm["rows_values"] == low_sm["rows_values"]
    if full_sm["columns_values"] and low_sm["columns_values"]:
        detail["columns_match"] = full_sm["columns_values"] == low_sm["columns_values"]

    # --- pixel spacing --------------------------------------------------
    fps = full_sm["pixel_spacing_values"]
    lps = low_sm["pixel_spacing_values"]
    if fps and lps:
        if len(fps) == 1 and len(lps) == 1:
            a, b = fps[0], lps[0]
            detail["pixel_spacing_match"] = (
                len(a) == len(b) and all(abs(x - y) <= PIXEL_SPACING_TOLERANCE_MM for x, y in zip(a, b))
            )
            detail["pixel_spacing_delta"] = [abs(x - y) for x, y in zip(a, b)] if len(a) == len(b) else None
        else:
            detail["pixel_spacing_match"] = False
            detail["notes"].append("PixelSpacing varies within at least one series")

    # --- orientation ----------------------------------------------------
    full_ors = unique_sorted([tuple(round(v, 6) for v in o) for o in full_sm["orientations"]])
    low_ors = unique_sorted([tuple(round(v, 6) for v in o) for o in low_sm["orientations"]])
    if full_ors and low_ors:
        detail["orientation_match"] = (
            len(full_ors) == 1 and len(low_ors) == 1 and
            all(abs(a - b) <= ORIENTATION_TOLERANCE for a, b in zip(full_ors[0], low_ors[0]))
        )

    # --- frame of reference --------------------------------------------
    ff = full_sm["frame_uids"]
    lf = low_sm["frame_uids"]
    detail["frame_of_reference_per_slice"] = False
    if ff and lf:
        # Some Siemens exports stamp a different FrameOfReferenceUID on every
        # instance. In that case a series-level set comparison is meaningless
        # and must not be reported as a mismatch.
        if len(ff) > 1 and len(ff) >= full_sm["file_count"] - 1:
            detail["frame_of_reference_per_slice"] = True
            detail["frame_of_reference_match"] = None
        elif len(lf) > 1 and len(lf) >= low_sm["file_count"] - 1:
            detail["frame_of_reference_per_slice"] = True
            detail["frame_of_reference_match"] = None
        else:
            detail["frame_of_reference_match"] = ff == lf

    # --- rescale / HU ---------------------------------------------------
    fs, fi = full_sm["rescale_slopes"], full_sm["rescale_intercepts"]
    ls, li = low_sm["rescale_slopes"], low_sm["rescale_intercepts"]
    if fs and ls and fi and li:
        detail["rescale_match"] = (
            len(fs) == 1 and len(ls) == 1 and len(fi) == 1 and len(li) == 1
            and abs(fs[0] - ls[0]) <= RESCALE_TOLERANCE
            and abs(fi[0] - li[0]) <= RESCALE_TOLERANCE
        )

    # --- slice geometry -------------------------------------------------
    fa = analyse_slice_positions(full_sm["positions"], full_sm["orientations"])
    la = analyse_slice_positions(low_sm["positions"], low_sm["orientations"])
    if not fa.get("ok") or not la.get("ok"):
        detail["notes"].append("Slice position comparison not possible (missing ImagePositionPatient)")
        return detail

    detail["slice_analysis_ok"] = True
    detail["orientation_variants_full"] = fa["orientation_variants"]
    detail["orientation_variants_low"] = la["orientation_variants"]
    detail["coverage_delta_mm"] = abs(fa["coverage_mm"] - la["coverage_mm"])
    detail["full_coverage_mm"] = fa["coverage_mm"]
    detail["low_coverage_mm"] = la["coverage_mm"]

    n = min(fa["n"], la["n"])
    max_inplane = 0.0
    max_normal = 0.0
    within = 0
    beyond = 0
    normal_full = fa["normal"]
    normal_low = la["normal"]
    angle_mismatch = _dot(normal_full, normal_low) < 1.0 - ORIENTATION_TOLERANCE

    for i in range(n):
        p_full = fa["positions"][i]
        p_low = la["positions"][i]
        d_normal = abs(_dot(p_full, normal_full) - _dot(p_low, normal_low))
        d_total = _dist(p_full, p_low)
        # in-plane component = sqrt(total^2 - normal^2), guarded
        d_inplane = math.sqrt(max(d_total ** 2 - d_normal ** 2, 0.0))
        max_normal = max(max_normal, d_normal)
        max_inplane = max(max_inplane, d_inplane)
        if d_total <= SLICE_POSITION_TOLERANCE_MM:
            within += 1
        else:
            beyond += 1

    detail.update(
        {
            "paired_slices": n,
            "within_tolerance": within,
            "beyond_tolerance": beyond,
            "max_inplane_mm": max_inplane,
            "max_normal_mm": max_normal,
            "normal_mismatch": angle_mismatch,
        }
    )
    return detail


def validate_pairs(summaries, csv_rows):
    logger.info("=" * 68)
    logger.info("PHASE 5: PATIENT PAIRING VALIDATION")
    logger.info("=" * 68)

    by_patient = defaultdict(list)
    for sm in summaries:
        for pid in sm["patient_ids"]:
            by_patient[pid].append(sm)

    csv_patient_ids = set()
    if csv_rows:
        for row in csv_rows:
            pid = row.get("PatientID", "").strip()
            if pid:
                csv_patient_ids.add(pid)

    results = {}
    for patient_id in sorted(by_patient):
        series_list = by_patient[patient_id]
        full = [s for s in series_list if s["dose_label"] == "FULL_DOSE"]
        low = [s for s in series_list if s["dose_label"] == "LOW_DOSE"]

        failures = []
        warnings = []

        if len(full) != 1 or len(low) != 1:
            failures.append(
                f"expected exactly 1 full-dose and 1 low-dose series, found "
                f"{len(full)} full / {len(low)} low (of {len(series_list)} series)"
            )
            results[patient_id] = {
                "classification": "FAILED",
                "why": "; ".join(failures),
                "warnings": "",
                "full": full[0] if full else None,
                "low": low[0] if low else None,
                "detail": {},
                "n_series": len(series_list),
            }
            continue

        f, l = full[0], low[0]
        if f["series_instance_uid"] == l["series_instance_uid"]:
            failures.append("full-dose and low-dose share the same SeriesInstanceUID")

        det = compare_pair_geometry(f, l)

        if det["rows_match"] is False:
            failures.append(f"Rows differ: {f['rows_values']} vs {l['rows_values']}")
        if det["columns_match"] is False:
            failures.append(f"Columns differ: {f['columns_values']} vs {l['columns_values']}")
        if det["pixel_spacing_match"] is False:
            warnings.append(
                f"PixelSpacing differs beyond {PIXEL_SPACING_TOLERANCE_MM} mm: "
                f"{f['pixel_spacing_values']} vs {l['pixel_spacing_values']}"
            )
        if det["orientation_match"] is False:
            failures.append("ImageOrientationPatient differs beyond tolerance")
        if det.get("frame_of_reference_per_slice"):
            # Not a defect: this export assigns a UID per instance, so a
            # series-level comparison cannot validate geometric alignment.
            pass
        elif det["frame_of_reference_match"] is False:
            warnings.append("FrameOfReferenceUID differs between the two series")
        if det["rescale_match"] is False:
            warnings.append(
                f"RescaleSlope/Intercept differ: "
                f"slope {f['rescale_slopes']} vs {l['rescale_slopes']}, "
                f"intercept {f['rescale_intercepts']} vs {l['rescale_intercepts']}"
            )

        if det["slice_analysis_ok"]:
            if f["file_count"] != l["file_count"]:
                warnings.append(
                    f"Slice count differs: {f['file_count']} vs {l['file_count']}"
                )
            if det["paired_slices"]:
                frac_beyond = det["beyond_tolerance"] / det["paired_slices"]
                if frac_beyond > SLICE_MISMATCH_FRACTION_FAIL:
                    failures.append(
                        f"{det['beyond_tolerance']}/{det['paired_slices']} paired slices exceed "
                        f"{SLICE_POSITION_TOLERANCE_MM} mm position tolerance"
                    )
                elif det["beyond_tolerance"] > 0:
                    warnings.append(
                        f"{det['beyond_tolerance']}/{det['paired_slices']} paired slices exceed "
                        f"{SLICE_POSITION_TOLERANCE_MM} mm position tolerance "
                        f"(max in-plane {det['max_inplane_mm']:.2f} mm, "
                        f"max normal {det['max_normal_mm']:.2f} mm)"
                    )
            if det["orientation_variants_full"] and det["orientation_variants_full"] > 1:
                warnings.append("ImageOrientationPatient varies within the full-dose series")
            if det["orientation_variants_low"] and det["orientation_variants_low"] > 1:
                warnings.append("ImageOrientationPatient varies within the low-dose series")
            if det.get("normal_mismatch"):
                failures.append("Slice normal directions are not aligned between series")
        else:
            warnings.append("Slice geometry comparison unavailable")

        # CSV cross-check (requirement 5.3)
        if csv_patient_ids:
            csv_check = patient_id in csv_patient_ids
            if not csv_check:
                warnings.append("PatientID not found in CSV metadata manifest")
        else:
            csv_check = "UNKNOWN"

        if failures:
            classification = "FAILED"
            why_text = "; ".join(failures)
        elif warnings:
            classification = "WARNING"
            why_text = "see warnings"
        else:
            classification = "VALIDATED"
            why_text = "all measured checks passed"

        results[patient_id] = {
            "classification": classification,
            "why": why_text,
            "warnings": "; ".join(warnings),
            "full": f,
            "low": l,
            "detail": det,
            "csv_patientid_check": csv_check,
            "n_series": len(series_list),
        }

    tally = defaultdict(int)
    for r in results.values():
        tally[r["classification"]] += 1
    logger.info(
        f"Patients: {len(results)}  VALIDATED={tally['VALIDATED']}  "
        f"WARNING={tally['WARNING']}  FAILED={tally['FAILED']}"
    )
    return results


# ---------------------------------------------------------------------------
# PHASE 6 -- REPORTS
# ---------------------------------------------------------------------------
def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    logger.info(f"Wrote {path} ({len(rows)} rows)")


def write_reports(env, manifest_commands, manifest_series, csv_rows, summaries,
                  results, records, elapsed):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- file_mapping.csv ---------------------------------------------
    mapping_rows = []
    for cmd in manifest_commands:
        mapping_rows.append(
            {
                "crdc_series_uuid": cmd["crdc_series_uuid"],
                "source_path": cmd["source"],
                "target": cmd["target"],
                "instance_uuid": cmd["instance_uuid"],
                "mapped_filename": "",
                "note": (
                    "whole-series wildcard: no per-file mapping available"
                    if cmd["wildcard"]
                    else "instance UUID from manifest"
                ),
            }
        )
    write_csv(
        REPORTS_DIR / "file_mapping.csv",
        ["crdc_series_uuid", "source_path", "target", "instance_uuid",
         "mapped_filename", "note"],
        mapping_rows,
    )

    # ---- dicom_inventory.csv ------------------------------------------
    inventory_rows = []
    for r in records:
        if "error" in r:
            inventory_rows.append(
                {
                    "filename": r.get("filename", ""),
                    "read_status": "ERROR",
                    "error": r["error"],
                }
            )
            continue
        inventory_rows.append(
            {
                "filename": r["filename"],
                "read_status": "OK",
                "error": "",
                "patient_id": r.get("PatientID") or "",
                "series_instance_uid": r.get("SeriesInstanceUID") or "",
                "study_instance_uid": r.get("StudyInstanceUID") or "",
                "sop_instance_uid": r.get("SOPInstanceUID") or "",
                "series_description": r.get("SeriesDescription") or "",
                "manufacturer": r.get("Manufacturer") or "",
                "modality": r.get("Modality") or "",
                "body_part_examined": r.get("BodyPartExamined") or "",
                "instance_number": r.get("InstanceNumber") if r.get("InstanceNumber") is not None else "",
                "rows": r.get("Rows") if r.get("Rows") is not None else "",
                "columns": r.get("Columns") if r.get("Columns") is not None else "",
                "pixel_spacing": join_floats(r["PixelSpacing"]) if r.get("PixelSpacing") else "",
                "slice_thickness": r.get("SliceThickness") if r.get("SliceThickness") is not None else "",
                "rescale_slope": r.get("RescaleSlope") if r.get("RescaleSlope") is not None else "",
                "rescale_intercept": r.get("RescaleIntercept") if r.get("RescaleIntercept") is not None else "",
                "image_position_patient": join_floats(r["ImagePositionPatient"]) if r.get("ImagePositionPatient") else "",
                "image_orientation_patient": join_floats(r["ImageOrientationPatient"]) if r.get("ImageOrientationPatient") else "",
                "frame_of_reference_uid": r.get("FrameOfReferenceUID") or "",
                "photometric_interpretation": r.get("PhotometricInterpretation") or "",
                "bits_allocated": r.get("BitsAllocated") if r.get("BitsAllocated") is not None else "",
                "pixel_representation": r.get("PixelRepresentation") if r.get("PixelRepresentation") is not None else "",
            }
        )
    write_csv(
        REPORTS_DIR / "dicom_inventory.csv",
        ["filename", "read_status", "error", "patient_id", "series_instance_uid",
         "study_instance_uid", "sop_instance_uid", "series_description", "manufacturer",
         "modality", "body_part_examined", "instance_number", "rows", "columns",
         "pixel_spacing", "slice_thickness", "rescale_slope", "rescale_intercept",
         "image_position_patient", "image_orientation_patient", "frame_of_reference_uid",
         "photometric_interpretation", "bits_allocated", "pixel_representation"],
        inventory_rows,
    )

    # ---- series_summary.csv -------------------------------------------
    series_rows = []
    for sm in summaries:
        zs = []
        for p in sm["positions"]:
            if len(p) >= 3:
                zs.append(p[2])
        series_rows.append(
            {
                "series_instance_uid": sm["series_instance_uid"],
                "series_description": sm["series_description"],
                "dose_label": sm["dose_label"],
                "is_full_dose": sm["is_full_dose"],
                "is_low_dose": sm["is_low_dose"],
                "patient_ids": ";".join(sm["patient_ids"]),
                "manufacturer": sm["manufacturer"],
                "modality": sm["modality"],
                "body_part_examined": sm["body_part_examined"],
                "file_count": sm["file_count"],
                "rows_values": ";".join(str(v) for v in sm["rows_values"]),
                "columns_values": ";".join(str(v) for v in sm["columns_values"]),
                "pixel_spacing_values": ";".join(join_floats(p) for p in sm["pixel_spacing_values"]),
                "slice_thickness_values": ";".join(str(v) for v in sm["slice_thickness_values"]),
                "rescale_slope_min": min(sm["rescale_slopes"]) if sm["rescale_slopes"] else "",
                "rescale_slope_max": max(sm["rescale_slopes"]) if sm["rescale_slopes"] else "",
                "rescale_intercept_min": min(sm["rescale_intercepts"]) if sm["rescale_intercepts"] else "",
                "rescale_intercept_max": max(sm["rescale_intercepts"]) if sm["rescale_intercepts"] else "",
                "image_position_z_min": min(zs) if zs else "",
                "image_position_z_max": max(zs) if zs else "",
                "instance_number_min": min(sm["instance_numbers"]) if sm["instance_numbers"] else "",
                "instance_number_max": max(sm["instance_numbers"]) if sm["instance_numbers"] else "",
                "n_distinct_frame_of_reference_uids": len(sm["frame_uids"]),
                "frame_of_reference_uids": (
                    "PER_SLICE_UID" if len(sm["frame_uids"]) > 1
                    else (";".join(sm["frame_uids"]) if sm["frame_uids"] else "")
                ),
                "expected_files_found": sm["expected_files_found"],
                "n_slices_with_position": sm["n_positions"],
            }
        )
    write_csv(
        REPORTS_DIR / "series_summary.csv",
        ["series_instance_uid", "series_description", "dose_label", "is_full_dose",
         "is_low_dose", "patient_ids", "manufacturer", "modality", "body_part_examined",
         "file_count", "rows_values", "columns_values", "pixel_spacing_values",
         "slice_thickness_values", "rescale_slope_min", "rescale_slope_max",
         "rescale_intercept_min", "rescale_intercept_max", "image_position_z_min",
         "image_position_z_max", "instance_number_min", "instance_number_max",
         "n_distinct_frame_of_reference_uids", "frame_of_reference_uids",
         "expected_files_found", "n_slices_with_position"],
        series_rows,
    )

    # ---- patient_pairing_audit.csv ------------------------------------
    pair_rows = []
    for pid, res in sorted(results.items()):
        det = res["detail"]
        f, l = res["full"], res["low"]
        pair_rows.append(
            {
                "patient_id": pid,
                "classification": res["classification"],
                "full_series_uid": f["series_instance_uid"] if f else "",
                "low_series_uid": l["series_instance_uid"] if l else "",
                "full_slices": f["file_count"] if f else "",
                "low_slices": l["file_count"] if l else "",
                "slice_count_difference": abs(f["file_count"] - l["file_count"]) if f and l else "",
                "rows_match": det.get("rows_match", ""),
                "columns_match": det.get("columns_match", ""),
                "pixel_spacing_match": det.get("pixel_spacing_match", ""),
                "pixel_spacing_full": ";".join(join_floats(p) for p in f["pixel_spacing_values"]) if f else "",
                "pixel_spacing_low": ";".join(join_floats(p) for p in l["pixel_spacing_values"]) if l else "",
                "orientation_match": det.get("orientation_match", ""),
                "frame_of_reference_match": (
                    "PER_SLICE_UID" if det.get("frame_of_reference_per_slice")
                    else det.get("frame_of_reference_match", "")
                ),
                "rescale_match": det.get("rescale_match", ""),
                "rescale_slope_full": ";".join(str(v) for v in f["rescale_slopes"]) if f else "",
                "rescale_slope_low": ";".join(str(v) for v in l["rescale_slopes"]) if l else "",
                "rescale_intercept_full": ";".join(str(v) for v in f["rescale_intercepts"]) if f else "",
                "rescale_intercept_low": ";".join(str(v) for v in l["rescale_intercepts"]) if l else "",
                "paired_slices_compared": det.get("paired_slices", ""),
                "slices_within_tolerance": det.get("within_tolerance", ""),
                "slices_beyond_tolerance": det.get("beyond_tolerance", ""),
                "max_inplane_deviation_mm": fmt(det.get("max_inplane_mm")),
                "max_normal_deviation_mm": fmt(det.get("max_normal_mm")),
                "coverage_full_mm": fmt(det.get("full_coverage_mm")),
                "coverage_low_mm": fmt(det.get("low_coverage_mm")),
                "coverage_delta_mm": fmt(det.get("coverage_delta_mm")),
                "position_tolerance_mm": SLICE_POSITION_TOLERANCE_MM,
                "csv_patientid_check": res.get("csv_patientid_check", "UNKNOWN"),
                "why": res["why"],
                "warnings": res["warnings"],
            }
        )
    write_csv(
        REPORTS_DIR / "patient_pairing_audit.csv",
        ["patient_id", "classification", "full_series_uid", "low_series_uid",
         "full_slices", "low_slices", "slice_count_difference", "rows_match",
         "columns_match", "pixel_spacing_match", "pixel_spacing_full", "pixel_spacing_low",
         "orientation_match", "frame_of_reference_match", "rescale_match",
         "rescale_slope_full", "rescale_slope_low", "rescale_intercept_full",
         "rescale_intercept_low", "paired_slices_compared", "slices_within_tolerance",
         "slices_beyond_tolerance", "max_inplane_deviation_mm", "max_normal_deviation_mm",
         "coverage_full_mm", "coverage_low_mm", "coverage_delta_mm",
         "position_tolerance_mm", "csv_patientid_check", "why", "warnings"],
        pair_rows,
    )

    write_markdown(env, manifest_commands, manifest_series, csv_rows, summaries,
                   results, records, elapsed)


def write_markdown(env, manifest_commands, manifest_series, csv_rows, summaries,
                   results, records, elapsed):
    total_files = len(records)
    errors = [r for r in records if "error" in r]
    valid_files = total_files - len(errors)

    patients = sorted({pid for sm in summaries for pid in sm["patient_ids"]})
    tally = defaultdict(int)
    for r in results.values():
        tally[r["classification"]] += 1

    full_series = [s for s in summaries if s["is_full_dose"]]
    low_series = [s for s in summaries if s["is_low_dose"]]
    unknown_series = [s for s in summaries if s["dose_label"] not in ("FULL_DOSE", "LOW_DOSE")]

    # Aggregate geometry numbers over measured pairs
    measured = [r for r in results.values() if r["detail"].get("paired_slices")]
    within_total = sum(r["detail"]["within_tolerance"] for r in measured)
    beyond_total = sum(r["detail"]["beyond_tolerance"] for r in measured)
    compared_total = sum(r["detail"]["paired_slices"] for r in measured)
    worst_inplane = max((r["detail"]["max_inplane_mm"] for r in measured), default=None)
    worst_normal = max((r["detail"]["max_normal_mm"] for r in measured), default=None)
    cov_deltas = [r["detail"]["coverage_delta_mm"] for r in measured
                  if r["detail"].get("coverage_delta_mm") is not None]

    all_slopes = sorted({v for sm in summaries for v in sm["rescale_slopes"]})
    all_intercepts = sorted({v for sm in summaries for v in sm["rescale_intercepts"]})

    lines = []
    add = lines.append
    add("# MedRestore Gen — Phase 2A DICOM Dataset Audit Report")
    add("")
    add(f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} — runtime {elapsed:.1f}s*")
    add("")
    add("Raw data was opened read-only. PixelData was never decoded.")
    add("")
    add("## A. Environment verification")
    add("")
    add(f"- .venv present: **{env.get('venv_exists')}**")
    add(f"- Python: {env.get('python_version', 'UNKNOWN')}")
    add(f"- pydicom: {env.get('pydicom_version', 'UNKNOWN')}")
    add(f"- PyTorch: {env.get('pytorch_version', 'UNKNOWN')}")
    add(f"- CUDA available: {env.get('cuda_available', 'UNKNOWN')}")
    add("")
    add("## B. Discovered DICOM files")
    add("")
    add(f"- Files in `datasets/raw`: **{total_files}**")
    add(f"- DICOM headers successfully parsed: **{valid_files}**")
    add(f"- Unreadable / invalid files: **{len(errors)}**")
    add("")
    add("## C. Valid vs invalid")
    add("")
    if errors:
        add(f"- {len(errors)} file(s) could not be parsed. See `dicom_inventory.csv` (read_status=ERROR).")
    else:
        add("- All files parsed; zero header read errors.")
    add("")
    add("## D. Patients and series")
    add("")
    add(f"- Unique PatientID values: **{len(patients)}**")
    add(f"- Unique SeriesInstanceUID values: **{len(summaries)}**")
    add(f"- s5cmd manifest series UUIDs: **{len(manifest_series)}**")
    add("")
    add("## E. Full-dose / low-dose identification")
    add("")
    add(f"- Series whose SeriesDescription says Full Dose: **{len(full_series)}**")
    add(f"- Series whose SeriesDescription says Low Dose: **{len(low_series)}**")
    add(f"- Series with unrecognised description: **{len(unknown_series)}**")
    add("")
    add("Dose labels come from the DICOM `SeriesDescription` (0008,103E) only — never from series order.")
    add("")
    if unknown_series:
        add("| SeriesInstanceUID | Description | Patients | Files |")
        add("|---|---|---|---|")
        for s in unknown_series:
            add(f"| `{s['series_instance_uid']}` | {s['series_description']} | "
                f"{','.join(s['patient_ids'])} | {s['file_count']} |")
        add("")
    add("## F. Patient pairing validation")
    add("")
    add(f"- VALIDATED: **{tally['VALIDATED']}**")
    add(f"- WARNING: **{tally['WARNING']}**")
    add(f"- FAILED: **{tally['FAILED']}**")
    add("")
    add("Tolerances used: slice position "
        f"**{SLICE_POSITION_TOLERANCE_MM} mm**, PixelSpacing "
        f"**{PIXEL_SPACING_TOLERANCE_MM} mm**, direction cosines "
        f"**{ORIENTATION_TOLERANCE}**, Rescale **{RESCALE_TOLERANCE}**.")
    add("")
    add("| Patient | Class | Full slices | Low slices | Beyond tolerance | Reason / warnings |")
    add("|---|---|---|---|---|---|")
    for pid, r in sorted(results.items()):
        det = r["detail"]
        reason = r["why"]
        if r["warnings"]:
            reason = f"{reason} | {r['warnings']}"
        if len(reason) > 180:
            reason = reason[:177] + "..."
        add(f"| {pid} | {r['classification']} | "
            f"{r['full']['file_count'] if r['full'] else '-'} | "
            f"{r['low']['file_count'] if r['low'] else '-'} | "
            f"{det.get('beyond_tolerance', '-')} | {reason} |")
    add("")
    add("## G. Geometry and alignment statistics")
    add("")
    if measured:
        add(f"- Patient pairs with a measurable slice-position comparison: **{len(measured)}**")
        add(f"- Paired slices compared: **{compared_total}**")
        add(f"- Within {SLICE_POSITION_TOLERANCE_MM} mm: **{within_total}**"
            f" ({100.0 * within_total / compared_total:.2f}%)")
        add(f"- Beyond tolerance: **{beyond_total}**")
        add(f"- Worst in-plane deviation: **{fmt(worst_inplane, 3)} mm**")
        add(f"- Worst normal-direction deviation: **{fmt(worst_normal, 3)} mm**")
        if cov_deltas:
            add(f"- Coverage (z-extent) difference between paired series: "
                f"min {min(cov_deltas):.2f} mm, median "
                f"{sorted(cov_deltas)[len(cov_deltas) // 2]:.2f} mm, max {max(cov_deltas):.2f} mm")
        add("")
        add("| Patient | Paired | Within | Beyond | Max in-plane (mm) | Max normal (mm) | Coverage Δ (mm) |")
        add("|---|---|---|---|---|---|---|")
        for pid, r in sorted(results.items()):
            det = r["detail"]
            if not det.get("paired_slices"):
                continue
            add(f"| {pid} | {det['paired_slices']} | {det['within_tolerance']} | "
                f"{det['beyond_tolerance']} | {fmt(det.get('max_inplane_mm'), 3)} | "
                f"{fmt(det.get('max_normal_mm'), 3)} | {fmt(det.get('coverage_delta_mm'), 3)} |")
    else:
        add("- **UNKNOWN** — no patient pair produced a measurable slice-position comparison.")
    add("")
    add("Pixel-alignment is **not** claimed from shared PatientID alone: the numbers above come from "
        "sorting every slice along its own slice normal (ImageOrientationPatient → cross product) and "
        "comparing paired positions with ImagePositionPatient.")
    add("")
    add("## H. HU metadata statistics")
    add("")
    add(f"- Distinct RescaleSlope values across all series: {all_slopes if all_slopes else 'UNKNOWN'}")
    add(f"- Distinct RescaleIntercept values across all series: {all_intercepts if all_intercepts else 'UNKNOWN'}")
    missing_hu = [s["series_instance_uid"] for s in summaries
                  if not s["rescale_slopes"] or not s["rescale_intercepts"]]
    add(f"- Series missing RescaleSlope/Intercept: {len(missing_hu)}")
    mismatched = [pid for pid, r in results.items() if r["detail"].get("rescale_match") is False]
    add(f"- Patient pairs whose RescaleSlope/Intercept differ: {len(mismatched)}"
        + (f" ({', '.join(mismatched)})" if mismatched else ""))
    add("")
    add("## I. Data integrity problems")
    add("")
    problems = []
    if errors:
        problems.append(f"{len(errors)} unreadable/invalid DICOM file(s).")
    for pid, r in sorted(results.items()):
        if r["classification"] in ("FAILED", "WARNING"):
            problems.append(f"{pid} [{r['classification']}]: {r['why']}"
                            + (f" | {r['warnings']}" if r["warnings"] else ""))
    if missing_hu:
        problems.append(f"{len(missing_hu)} series lack RescaleSlope/Intercept.")
    if not problems:
        problems.append("None detected by the checks that could be measured.")
    add("\n".join(f"- {p}" for p in problems))
    add("")
    add("## J. Recommended next steps")
    add("")
    add("\n".join([
        "- Review every WARNING/FAILED patient in `patient_pairing_audit.csv` before any resampling.",
        "- Provide the CSV metadata manifest at the documented path to enable the PatientID cross-check "
        "(currently UNKNOWN).",
        "- Supply a per-file download manifest (instance-level, not `*` wildcard) if you need "
        "crdc_series_uuid → filename traceability; the current manifest cannot provide it.",
        "- Do not build train/val/test splits or overlays until the pairing classification is accepted.",
    ]))
    add("")
    add("## Manifest reconstruction notes")
    add("")
    add(f"- s5cmd commands parsed: {len(manifest_commands)}; unique series UUIDs: {len(manifest_series)}.")
    wildcard = sum(1 for c in manifest_commands if c["wildcard"])
    if wildcard:
        add(f"- {wildcard} command(s) use `*` whole-series copies, so per-file filename ↔ "
            "crdc_series_uuid association is **UNKNOWN** from this manifest.")
    add(f"- CSV metadata manifest: "
        + (f"{len(csv_rows)} rows parsed." if csv_rows else "**not found** — CSV join is UNKNOWN."))
    if len(manifest_series) != len(summaries):
        add(f"- Manifest series count ({len(manifest_series)}) differs from DICOM series count "
            f"({len(summaries)}) — investigate.")
    add("")

    path = REPORTS_DIR / "dataset_audit_report.md"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    logger.info(f"Wrote {path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    refresh = "--refresh" in sys.argv
    started = time.time()

    logger.info("MedRestore Gen — Phase 2A DICOM dataset audit")
    env = verify_environment()
    manifest_commands, manifest_series = parse_s5cmd_manifest(S5CMD_MANIFEST)
    csv_rows = parse_csv_manifest(CSV_MANIFEST)

    records = read_all_headers(refresh=refresh)
    series = aggregate_series(records)
    summaries = summarise_series(series)
    results = validate_pairs(summaries, csv_rows)

    write_reports(env, manifest_commands, manifest_series, csv_rows, summaries,
                  results, records, time.time() - started)

    # Console summary
    total = len(records)
    errors = sum(1 for r in records if "error" in r)
    tally = defaultdict(int)
    for r in results.values():
        tally[r["classification"]] += 1
    measured = [r for r in results.values() if r["detail"].get("paired_slices")]
    beyond = sum(r["detail"]["beyond_tolerance"] for r in measured)
    compared = sum(r["detail"]["paired_slices"] for r in measured)

    logger.info("=" * 68)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"  files inspected      : {total} ({errors} errors)")
    logger.info(f"  series / patients    : {len(summaries)} / {len(results)}")
    logger.info(f"  full / low dose      : {sum(1 for s in summaries if s['is_full_dose'])} / "
                f"{sum(1 for s in summaries if s['is_low_dose'])}")
    logger.info(f"  pairs VALIDATED      : {tally['VALIDATED']}")
    logger.info(f"  pairs WARNING        : {tally['WARNING']}")
    logger.info(f"  pairs FAILED         : {tally['FAILED']}")
    logger.info(f"  slice pairs compared : {compared} "
                f"({beyond} beyond {SLICE_POSITION_TOLERANCE_MM} mm)")
    logger.info(f"  runtime              : {time.time() - started:.1f}s")
    logger.info("=" * 68)


if __name__ == "__main__":
    main()
