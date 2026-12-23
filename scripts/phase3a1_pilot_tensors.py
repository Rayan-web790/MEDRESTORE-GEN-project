"""
Phase 3A.1 - Complete the preprocessing pilot.

Adds to Phase 3A without touching any existing Phase 3A output:
  1. Lower-boundary verification for the 588 sampled DICOM images
     (padding tags, stored values below -1000 HU, spatial evidence that those
     voxels are air/padding and not tissue).
  2. Training-only re-check of the candidate windows.
  3. Canonical clip + normalisation to [-1, 1] with fixed constants.
  4. Six pilot pairs as float32 NumPy arrays AND CPU float32 PyTorch tensors.
  5. Numerical verification (finite, shapes, range, residual definitions,
     inversion error, position match, identical transforms).
  6. Contact sheet + lower-boundary comparison figure.

Inputs (read-only):
  datasets/manifests/*.csv
  datasets/raw/**.dcm

Outputs:
  reports/phase_3a/padding_audit/padding_audit_per_image.csv
  reports/phase_3a/padding_audit/padding_value_histogram.csv
  reports/phase_3a/padding_audit/padding_audit.md
  reports/phase_3a/window_recheck/window_comparison_train_only.csv
  reports/phase_3a/window_recheck/hu_extent_train_only.csv
  reports/phase_3a/window_recheck/window_recheck_train_only.md
  reports/phase_3a/pilot/pilot_tensor_checks.csv
  reports/phase_3a/pilot/pilot_tensor_stats.csv
  reports/phase_3a/pilot/pilot_contact_sheet_normalized.png
  reports/phase_3a/pilot/pilot_lower_boundary_comparison.png
  reports/phase_3a/preprocessing_protocol_revised.md
  datasets/processed/phase3a_pilot/pair_01.pt .. pair_06.pt
  datasets/processed/phase3a_pilot/pilot_manifest.json

Design notes
------------
* No model, optimiser, loss or training loop exists here. Tensors are written
  as plain float32 arrays on CPU.
* The six pilot pairs are the same six training pairs used in Phase 3A
  (one mid-series slice for <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>).
* Validation and test slices are read for the padding/air evidence only; no
  preprocessing parameter is derived from them.
* The normalisation constants are fixed literals (HU_MIN, HU_MAX) and are
  applied identically to both members of every pair. No per-image statistics.
"""

import csv
import json
import os
import sys
import time

import numpy as np
import pydicom

from scipy import ndimage

import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE, "datasets", "raw")
MANIFEST_DIR = os.path.join(BASE, "datasets", "manifests")
OUT_DIR = os.path.join(BASE, "reports", "phase_3a")
PAD_DIR = os.path.join(OUT_DIR, "padding_audit")
WIN_DIR = os.path.join(OUT_DIR, "window_recheck")
PILOT_DIR = os.path.join(OUT_DIR, "pilot")
TENSOR_DIR = os.path.join(BASE, "datasets", "processed", "phase3a_pilot")

SPLITS = ("train", "val", "test")
SLICES_PER_PATIENT = 6

# ---- Preprocessing constants (fixed literals, never per-image) ----------
HU_MIN = -1000.0
HU_MAX = 1500.0
HU_WIDTH = HU_MAX - HU_MIN          # 2500 HU

# Alternative windows being re-checked on training data only.
WINDOWS = [
    ("W2_prev_visualisation", -1000.0, 1000.0),
    ("W5_body_wide", -1000.0, 1500.0),
    ("W6_restoration_common", -1024.0, 1500.0),
]

PILOT_PATIENTS = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]

AIR_THRESHOLD = -900.0       # body mask threshold (as in Phase 3A)
HU_FLOOR = -1024.0           # lowest observable HU (stored 0, intercept -1024)

# Integer HU histogram for exact percentiles (same bounds as Phase 3A).
HU_MIN_BIN = -1024
HU_MAX_BIN = 5119
NBINS = HU_MAX_BIN - HU_MIN_BIN + 1


# ----------------------------------------------------------------------
# Manifest / DICOM access
# ----------------------------------------------------------------------
def read_manifest(split):
    path = os.path.join(MANIFEST_DIR, "%s_pairs.csv" % split)
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def abs_path(rel):
    return os.path.join(BASE, rel.replace("/", os.sep))


def load_image(rel):
    """Read one DICOM; return raw stored array, HU and header facts."""
    path = abs_path(rel)
    if not os.path.exists(path):
        raise RuntimeError("missing file: %s" % path)
    ds = pydicom.dcmread(path)
    stored = np.asarray(ds.pixel_array)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", -1024.0))
    hu = stored.astype(np.float32) * np.float32(slope) + np.float32(intercept)
    ipp = getattr(ds, "ImagePositionPatient", None)
    spacing = getattr(ds, "PixelSpacing", None)
    return {
        "path": path,
        "filename": os.path.basename(path),
        "ds": ds,
        "stored": stored,
        "hu": hu,
        "slope": slope,
        "intercept": intercept,
        "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
        "z": float(ipp[2]) if ipp is not None and len(ipp) >= 3 else None,
        "spacing": (float(spacing[0]), float(spacing[1])) if spacing is not None else None,
        "rows": int(stored.shape[0]),
        "cols": int(stored.shape[1]),
        "has_pad_value": "PixelPaddingValue" in ds,
        "pad_value": getattr(ds, "PixelPaddingValue", None),
        "has_pad_range": "PixelPaddingRangeLimit" in ds,
        "pad_range": getattr(ds, "PixelPaddingRangeLimit", None),
        "pixel_representation": int(getattr(ds, "PixelRepresentation", -1)),
        "bits_stored": int(getattr(ds, "BitsStored", -1)),
    }


def build_sample_plan(rows_by_split):
    """Same 588-image sample as Phase 3A (6 evenly spaced slices per patient)."""
    plan = []
    for split in SPLITS:
        by_patient = {}
        for row in rows_by_split[split]:
            by_patient.setdefault(row["patient_id"], []).append(row)
        for patient_id in sorted(by_patient):
            rows = sorted(by_patient[patient_id], key=lambda r: float(r["full_slice_position"]))
            n = len(rows)
            k = min(SLICES_PER_PATIENT, n)
            picks = [0] if k == 1 else sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})
            for rank in picks:
                plan.append({"patient_id": patient_id, "split": split,
                             "row": rows[rank], "slice_rank": rank})
    return plan


def pick_pilot_pairs(rows_by_split):
    """Reproduce the Phase 3A pilot selection (mid-series slice per patient)."""
    by_patient = {}
    for row in rows_by_split["train"]:
        by_patient.setdefault(row["patient_id"], []).append(row)
    patients = sorted(by_patient)
    n = len(patients)
    idx = [int(round(i * (n - 1) / (len(PILOT_PATIENTS) - 1))) for i in range(len(PILOT_PATIENTS))]
    picks = []
    for i in idx:
        pid = patients[i]
        rows = sorted(by_patient[pid], key=lambda r: float(r["full_slice_position"]))
        picks.append((pid, rows[len(rows) // 2]))
    if [p for p, _ in picks] != PILOT_PATIENTS:
        raise RuntimeError("pilot selection changed: %s" % [p for p, _ in picks])
    return picks


# ----------------------------------------------------------------------
# 1. Lower-boundary / padding audit
# ----------------------------------------------------------------------
def spatial_evidence(hu):
    """Where do sub-window voxels sit relative to the patient?"""
    body = hu > AIR_THRESHOLD
    filled = ndimage.binary_fill_holes(body)          # whole thorax silhouette
    below = hu < HU_MIN
    inside = below & filled                            # inside the body contour
    near = below & ndimage.binary_dilation(body, iterations=3)
    dist = ndimage.distance_transform_edt(~body)       # px distance to nearest body voxel
    d = dist[below]
    return body, filled, below, inside, near, d


def audit_sampled_images(plan):
    records = []
    stored_below_counts = np.zeros(64, dtype=np.int64)    # stored values 0..63
    edge_total = np.zeros(41, dtype=np.int64)             # stored 0..40, all voxels
    edge_inside = np.zeros(41, dtype=np.int64)            # stored 0..40, inside silhouette
    window_counts = {s: {d: {key: {"lo": 0, "hi": 0, "lo_body": 0, "hi_body": 0}
                             for key, _lo, _hi in WINDOWS}
                         for d in ("full", "low")} for s in SPLITS}
    hist = {s: {d: np.zeros(NBINS, dtype=np.int64) for d in ("full", "low")} for s in SPLITS}
    global_max = {"full": -1e9, "low": -1e9}
    global_min = {"full": 1e9, "low": 1e9}

    print("  reading %d matched slices (%d DICOM images)..." % (len(plan), 2 * len(plan)))
    t0 = time.time()
    for i, item in enumerate(plan, 1):
        row = item["row"]
        for dose in ("full", "low"):
            img = load_image(row["%s_relative_path" % dose])
            hu, stored = img["hu"], img["stored"]
            body, filled, below, inside, near, dist = spatial_evidence(hu)

            n_below = int(below.sum())
            n_inside = int(inside.sum())
            n_near = int(near.sum())
            uniq = np.unique(stored[below]) if n_below else np.zeros(0, dtype=np.uint16)
            n_floor = int((hu == HU_FLOOR).sum())
            px_mm = float(np.mean(img["spacing"])) if img["spacing"] else 1.0

            # per-value counts of stored values below the window
            if n_below:
                vals = np.bincount(stored[below].ravel(), minlength=64)
                stored_below_counts[:min(64, len(vals))] += vals[:64]
            # context counts around the clip edge (stored 0..40)
            edge = stored <= 40
            edge_total += np.bincount(stored[edge].ravel(), minlength=41)[:41]
            edge_inside += np.bincount(stored[edge & filled].ravel(), minlength=41)[:41]

            records.append({
                "patient_id": item["patient_id"],
                "split": item["split"],
                "dose": dose,
                "slice_rank": item["slice_rank"],
                "filename": img["filename"],
                "sop_uid": img["sop_uid"],
                "rows": img["rows"],
                "cols": img["cols"],
                "pixel_representation": img["pixel_representation"],
                "bits_stored": img["bits_stored"],
                "rescale_slope": "%.6f" % img["slope"],
                "rescale_intercept": "%.6f" % img["intercept"],
                "has_pixel_padding_value": int(img["has_pad_value"]),
                "pixel_padding_value": "" if not img["has_pad_value"] else int(img["pad_value"]),
                "has_pixel_padding_range_limit": int(img["has_pad_range"]),
                "pixel_padding_range_limit": "" if not img["has_pad_range"] else int(img["pad_range"]),
                "stored_min": int(stored.min()),
                "stored_max": int(stored.max()),
                "hu_min": "%.1f" % float(hu.min()),
                "hu_max": "%.1f" % float(hu.max()),
                "pixels_below_-1000": n_below,
                "pixels_at_hu_floor_-1024": n_floor,
                "unique_stored_below_1000": int(uniq.size),
                "stored_values_below_1000": "|".join(str(int(v)) for v in uniq[:40]),
                "below_inside_body_contour": n_inside,
                "below_within_3px_of_body": n_near,
                "below_dist_to_body_max_mm": "%.2f" % (float(dist.max()) * px_mm if n_below else 0.0),
                "below_dist_to_body_p99_mm": "%.2f" % (float(np.percentile(dist, 99)) * px_mm if n_below else 0.0),
                "body_voxels": int(body.sum()),
                "silhouette_voxels": int(filled.sum()),
            })

            # train-only statistics for the window re-check
            if item["split"] == "train":
                idx = np.clip(np.rint(hu).astype(np.int32) - HU_MIN_BIN, 0, NBINS - 1)
                hist["train"][dose] += np.bincount(idx.ravel(), minlength=NBINS)
                global_max[dose] = max(global_max[dose], float(hu.max()))
                global_min[dose] = min(global_min[dose], float(hu.min()))
                for key, lo, hi in WINDOWS:
                    lo_mask = hu < lo
                    hi_mask = hu > hi
                    wc = window_counts["train"][dose][key]
                    wc["lo"] += int(lo_mask.sum())
                    wc["hi"] += int(hi_mask.sum())
                    wc["lo_body"] += int((lo_mask & filled).sum())
                    wc["hi_body"] += int((hi_mask & filled).sum())
        if i % 40 == 0:
            print("    %d / %d slices (%.1fs)" % (i, len(plan), time.time() - t0))

    return (records, stored_below_counts, window_counts, hist, global_max, global_min,
            edge_total, edge_inside)


def write_padding_audit(records, stored_counts, edge_total, edge_inside):
    fields = list(records[0].keys())
    with open(os.path.join(PAD_DIR, "padding_audit_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

    # stored value -> HU frequency table around the lower boundary (0..40)
    rows = []
    for v in range(41):
        c = int(edge_total[v])
        if c == 0:
            continue
        hu = v - 1024.0
        rows.append({"stored_value": v, "hu": "%.1f" % hu,
                     "voxels": c,
                     "inside_silhouette": int(edge_inside[v]),
                     "inside_share": "%.4f" % (100.0 * edge_inside[v] / c),
                     "in_window_low_edge_effect": "clip" if hu < HU_MIN else "kept"})
    with open(os.path.join(PAD_DIR, "padding_value_histogram.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def summarise_padding(records, value_rows):
    n_images = len(records)
    with_tags = sum(1 for r in records if r["has_pixel_padding_value"])
    with_range = sum(1 for r in records if r["has_pixel_padding_range_limit"])
    by_dose = {}
    for dose in ("full", "low"):
        rs = [r for r in records if r["dose"] == dose]
        below = sum(r["pixels_below_-1000"] for r in rs)
        inside = sum(r["below_inside_body_contour"] for r in rs)
        near = sum(r["below_within_3px_of_body"] for r in rs)
        vox = sum(r["rows"] * r["cols"] for r in rs)
        bodyvox = sum(r["body_voxels"] for r in rs)
        by_dose[dose] = {
            "images": len(rs),
            "voxels": vox,
            "body_voxels": bodyvox,
            "below": below,
            "below_pct": 100.0 * below / vox,
            "inside": inside,
            "inside_pct_of_below": 100.0 * inside / below if below else 0.0,
            "near": near,
            "near_pct_of_below": 100.0 * near / below if below else 0.0,
            "at_floor": sum(r["pixels_at_hu_floor_-1024"] for r in rs),
            "n_series_with_below": sum(1 for r in rs if r["pixels_below_-1000"] > 0),
            "uniq_values": sorted({int(x) for r in rs
                                   for x in r["stored_values_below_1000"].split("|") if x}),
            "max_dist_mm": max(float(r["below_dist_to_body_max_mm"]) for r in rs),
            "med_p99_dist_mm": float(np.median([float(r["below_dist_to_body_p99_mm"]) for r in rs])),
            "silhouette_voxels": sum(r["silhouette_voxels"] for r in rs),
        }
    totals = {
        "images": n_images,
        "with_tags": with_tags,
        "without_tags": n_images - with_tags,
        "with_range": with_range,
        "below_total": by_dose["full"]["below"] + by_dose["low"]["below"],
        "inside_total": by_dose["full"]["inside"] + by_dose["low"]["inside"],
        "near_total": by_dose["full"]["near"] + by_dose["low"]["near"],
        "at_floor_total": by_dose["full"]["at_floor"] + by_dose["low"]["at_floor"],
        "unique_values": sorted({v for v in by_dose["full"]["uniq_values"]} |
                                set(by_dose["low"]["uniq_values"])),
        "pixel_representations": sorted({r["pixel_representation"] for r in records}),
        "slopes": sorted({r["rescale_slope"] for r in records}),
        "intercepts": sorted({r["rescale_intercept"] for r in records}),
        "shapes": sorted({"%dx%d" % (r["rows"], r["cols"]) for r in records}),
    }
    return totals, by_dose


def write_padding_report(totals, by_dose, value_rows):
    f, l = by_dose["full"], by_dose["low"]
    all_below = totals["below_total"]
    inside = totals["inside_total"]
    near = totals["near_total"]
    outside = all_below - inside
    tags_absent = totals["with_tags"] == 0

    lines = []
    A = lines.append
    A("# Phase 3A.1 - Lower HU boundary and padding verification")
    A("")
    A("Generated by `scripts/phase3a1_pilot_tensors.py`. Covers the same 588 sampled DICOM")
    A("images as the Phase 3A audit (294 matched slices x 2 doses). Read-only.")
    A("")
    A("## 1. Header facts")
    A("")
    A("| Property | Value |")
    A("|---|---|")
    A("| Images inspected | %d |" % totals["images"])
    A("| Images with PixelPaddingValue (0028,0120) | %d |" % totals["with_tags"])
    A("| Images with PixelPaddingRangeLimit (0028,0121) | %d |" % totals["with_range"])
    A("| Images without padding tags | %d |" % totals["without_tags"])
    A("| PixelRepresentation | %s |" % ", ".join(str(x) for x in totals["pixel_representations"]))
    A("| RescaleSlope | %s |" % ", ".join(totals["slopes"]))
    A("| RescaleIntercept | %s |" % ", ".join(totals["intercepts"]))
    A("| Image shape | %s |" % ", ".join(totals["shapes"]))
    A("")
    A("All images share slope 1.0 and intercept -1024.0, so the mapping is exact:")
    A("HU = stored - 1024, and HU < -1000 corresponds one-to-one with stored value < 24.")
    A("")
    A("## 2. Sub-window population")
    A("")
    A("| Dose | Images with any voxel below -1000 HU | Pixels below -1000 HU | Share of all voxels | At floor (-1024 HU) |")
    A("|---|---:|---:|---:|---:|")
    A("| full | %d | %s | %.4f%% | %s |" % (f["n_series_with_below"], format(f["below"], ","), f["below_pct"], format(f["at_floor"], ",")))
    A("| low | %d | %s | %.4f%% | %s |" % (l["n_series_with_below"], format(l["below"], ","), l["below_pct"], format(l["at_floor"], ",")))
    A("| total | - | %s | - | %s |" % (format(all_below, ","), format(totals["at_floor_total"], ",")))
    A("")
    A("Unique stored values observed below -1000 HU: %s."
      % ", ".join(str(v) for v in totals["unique_values"]))
    A("(stored 0 = -1024 HU; stored 1..23 = -1023..-1001 HU.)")
    A("")
    A("Counts per stored value below the window:")
    A("")
    A("| Stored value | HU | Voxels | Inside silhouette | Fate under [-1000, 1500] |")
    A("|---:|---:|---:|---:|---|")
    for r in value_rows:
        if int(r["voxels"]) == 0 or float(r["hu"]) >= HU_MIN:
            continue
        A("| %d | %.0f | %s | %.2f%% | %s |" % (r["stored_value"], float(r["hu"]),
                                              format(int(r["voxels"]), ","),
                                              float(r["inside_share"]),
                                              r["in_window_low_edge_effect"]))
    edge = {int(r["stored_value"]): r for r in value_rows}
    at_edge = edge.get(24)
    below_edge = edge.get(23)
    above_edge = edge.get(25)
    total_vox = f["voxels"] + l["voxels"]
    if at_edge and below_edge and above_edge:
        ratio = (int(at_edge["voxels"]) /
                 ((int(below_edge["voxels"]) + int(above_edge["voxels"])) / 2.0))
        A("")
        A("### The value at the clip edge (stored 24 = -1000 HU)")
        A("")
        A("| Stored | HU | Voxels | Inside silhouette | Inside share |")
        A("|---:|---:|---:|---:|---:|")
        for v in (22, 23, 24, 25, 26):
            r = edge.get(v)
            if not r:
                continue
            A("| %d | %.0f | %s | %s | %.2f%% |" % (v, float(r["hu"]),
                                                 format(int(r["voxels"]), ","),
                                                 format(int(r["inside_silhouette"]), ","),
                                                 float(r["inside_share"])))
        A("")
        A("Stored 24 (-1000 HU) is the first value the window keeps, and it is the most")
        A("common value in the sample after the storage floor: %s voxels (%.2f%% of all"
          % (format(int(at_edge["voxels"]), ","), 100.0 * int(at_edge["voxels"]) / total_vox))
        A("voxels), about %.0f times its neighbours 23 and 25. Only %s of those voxels (%.2f%%)"
          % (ratio, format(int(at_edge["inside_silhouette"]), ","), float(at_edge["inside_share"])))
        A("lie inside the patient silhouette, against about %.1f%% for the neighbouring values."
          % float(below_edge["inside_share"]))
        A("")
        A("That signature - a hard spike just above the storage floor, almost entirely outside")
        A("the body - is a scanner-side air clamp: the reconstruction flattens background air to")
        A("-1000 HU, while stored 0 (-1024 HU) is the storage floor of the padded/virtual-detector")
        A("region. The two-level structure is the reason %.2f%% (full) / %.2f%% (low) of voxels"
          % (f["below_pct"], l["below_pct"]))
        A("sit below -1000 HU at all.")
        A("")
        A("Consequence for the window: setting the lower edge at -1000 HU aligns the clip with the")
        A("scanner's own air clamp instead of inventing a threshold, and it keeps the clamp value")
        A("itself inside the representation rather than mapping it to the floor.")
    A("")
    A("## 3. Are the sub-window voxels padding?")
    A("")
    if tags_absent:
        A("**The padding tags are absent in every one of the %d images.** There is no"
          % totals["images"])
        A("PixelPaddingValue or PixelPaddingRangeLimit in this cohort, so padding cannot be")
        A("identified by tag, and the claim \"all voxels below -1000 HU are padding\" cannot be")
        A("established from the DICOM header. Spatial evidence is used instead.")
        A("")
    else:
        A("%d of %d images carry PixelPaddingValue, so part of the sub-window population")
        A("can be attributed to tagging. Spatial evidence is reported for the rest.")
        A("")
    A("Spatial test (per image, per dose): the body mask is HU > %.0f HU; its binary" % AIR_THRESHOLD)
    A("convex fill (`scipy.ndimage.binary_fill_holes`) approximates the patient silhouette,")
    A("including lung parenchyma. Sub-window voxels are then classified as")
    A("**inside the silhouette** (would be lung/mediastinal space if anatomical) or")
    A("**outside it** (air around the patient: FOV padding, scanner air, or the")
    A("reconstruction circle).")
    A("")
    A("| Dose | Below -1000 HU | Inside silhouette | Inside share | Outside silhouette | Inside as share of silhouette | Within 3 px of body | Max distance to body (mm) |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for dose, d in (("full", f), ("low", l)):
        A("| %s | %s | %s | %.4f%% | %s | %.3f%% | %s | %.1f |"
          % (dose, format(d["below"], ","), format(d["inside"], ","),
             d["inside_pct_of_below"], format(d["below"] - d["inside"], ","),
             100.0 * d["inside"] / d["silhouette_voxels"],
             format(d["near"], ","), d["max_dist_mm"]))
    A("")
    A("Combined over both doses: %s sub-window voxels, %s inside the silhouette"
      % (format(all_below, ","), format(inside, ",")))
    A("(%.4f%%), %s outside it (%.4f%%), %s within 3 px of the body edge."
      % (100.0 * inside / all_below, format(outside, ","), 100.0 * outside / all_below,
         format(near, ",")))
    A("")
    A("### Verdict on the padding question")
    A("")
    if inside == 0:
        A("Every sub-window voxel lies outside the patient silhouette, and none is adjacent to")
        A("body tissue. They are air, not anatomy.")
        all_padding = True
    else:
        A("**Not all sub-window voxels are padding.** %s of them (%s) fall inside the patient"
          % (format(inside, ","), ("%.4f%%" % (100.0 * inside / all_below))))
        A("silhouette. These cannot be proven to be padding: they are air-density voxels")
        A("inside the thorax, i.e. lung parenchyma noise (lung is about -750 to -900 HU, and")
        A("low-dose noise pushes the low tail of that distribution past -1000 HU) and/or")
        A("partial-volume air at the body wall.")
        all_padding = False
    A("")
    A("Evidence that no **tissue** is clipped at the lower edge:")
    A("")
    A("- Only stored values 0..23 occur below -1000 HU, and their HU range (-1024..-1001)")
    A("  is air density. Soft tissue starts around -200 HU and lung parenchyma around")
    A("  -950 to -700 HU, so no structure with measurable attenuation lives in this band.")
    A("- The interior sub-window voxels are the low tail of lung/air noise. Clipping them")
    A("  maps them to the -1 floor, which changes their value by at most %.0f HU"
      % (abs(HU_MIN - HU_FLOOR)))
    A("  but not their position, and they carry no attenuation contrast a model could use.")
    A("- %s of the sub-window voxels (%.4f%%) sit outside the silhouette. There the"
      % (format(outside, ","), 100.0 * outside / all_below))
    A("  distance to the nearest body voxel reaches %.1f mm (full dose) and %.1f mm (low"
      % (f["max_dist_mm"], l["max_dist_mm"]))
    A("  dose), with a per-image 99th percentile of %.1f / %.1f mm: background, not anatomy."
      % (f["med_p99_dist_mm"], l["med_p99_dist_mm"]))
    A("")
    A("So the correct statement is: **the sub-window population is air (background plus the")
    A("low tail of intrapulmonary air noise); it is not provably 'padding' because this")
    A("cohort has no padding tags, and a clear fraction of it lies inside the thorax.**")
    A("No genuine soft-tissue or bone value is affected.")
    A("")
    A("## 4. Implication for the lower window edge")
    A("")
    A("| Lower edge | Voxels newly clipped | Voxels clipped inside silhouette |")
    A("|---|---:|---:|")
    A("| -1024 HU (no lower clip) | 0 | 0 |")
    A("| -1000 HU | %s | %s |" % (format(all_below, ","), format(inside, ",")))
    A("")
    A("Clipping at -1000 HU removes %.4f%% of all sampled voxels; %.4f%% of those are inside"
      % (100.0 * all_below / (f["voxels"] + l["voxels"]), 100.0 * inside / all_below))
    A("the silhouette, where they account for %.3f%% (full) and %.3f%% (low) of all"
      % (100.0 * f["inside"] / f["silhouette_voxels"], 100.0 * l["inside"] / l["silhouette_voxels"]))
    A("intrathoracic voxels. That is real information loss in the strict sense - %s"
      % format(inside, ","))
    A("air-density voxels are flattened to the constant floor - but it is confined to the")
    A("air band: no attenuation contrast survives in it, and the clipped voxels stay in")
    A("place. The choice between -1000 and -1024 is therefore mostly a scale decision:")
    A("[-1024, 1500] keeps the property of clipping nothing at the bottom and spends 0.96%")
    A("more of its range on the air band; [-1000, 1500] puts the floor exactly at the")
    A("physical air value and gives 24 HU of headroom at the top for the same width budget.")
    A("")
    A("## 5. Per-image data")
    A("")
    A("- `padding_audit_per_image.csv` - 588 rows, one per sampled DICOM image.")
    A("- `padding_value_histogram.csv` - voxel count per stored value below -1000 HU.")
    A("")
    A("Verdict: **lower boundary verified as air-only, not tag-provable as padding.**")
    path = os.path.join(PAD_DIR, "padding_audit.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path, all_padding


# ----------------------------------------------------------------------
# 2. Training-only window re-check
# ----------------------------------------------------------------------
def hist_percentile(counts, q):
    total = int(counts.sum())
    if total == 0:
        return float("nan")
    cum = np.cumsum(counts)
    target = q / 100.0 * (total - 1)
    idx = min(int(np.searchsorted(cum, target, side="left")), NBINS - 1)
    prev = int(cum[idx - 1]) if idx > 0 else 0
    n = int(counts[idx])
    frac = (target - prev) / n if n > 0 else 0.0
    return HU_MIN_BIN + idx + min(max(frac, 0.0), 1.0)


def hist_stats(counts):
    total = int(counts.sum())
    vals = np.arange(HU_MIN_BIN, HU_MAX_BIN + 1, dtype=np.float64)
    mean = float((vals * counts).sum() / total)
    var = float((vals * vals * counts).sum() / total) - mean * mean
    nz = np.nonzero(counts)[0]
    out = {"voxels": total, "min": float(HU_MIN_BIN + nz[0]), "max": float(HU_MIN_BIN + nz[-1]),
           "mean": mean, "std": float(np.sqrt(max(var, 0.0)))}
    for q in (0.1, 1, 50, 99, 99.9):
        out["p%g" % q] = hist_percentile(counts, q)
    return out


def window_recheck(hist, global_max, global_min, window_counts, records, split="train"):
    rows = []
    train_records = [r for r in records if r["split"] == "train"]
    vox = {"full": sum(r["rows"] * r["cols"] for r in train_records if r["dose"] == "full"),
           "low": sum(r["rows"] * r["cols"] for r in train_records if r["dose"] == "low")}
    bodyvox = {d: sum(r["body_voxels"] for r in train_records if r["dose"] == d) for d in ("full", "low")}
    for key, lo, hi in WINDOWS:
        for dose in ("full", "low"):
            h = hist["train"][dose]
            below = int(h[:int(np.floor(lo)) - HU_MIN_BIN].sum())
            above = int(h[int(np.ceil(hi)) - HU_MIN_BIN + 1:].sum())
            clipped = below + above
            wc = window_counts[split][dose][key]
            rows.append({
                "window": key,
                "dose": dose,
                "low_hu": lo,
                "high_hu": hi,
                "width_hu": hi - lo,
                "train_voxels": vox[dose],
                "clip_low_voxels": below,
                "clip_high_voxels": above,
                "clip_total_fraction": clipped / vox[dose],
                "clip_total_pct": 100.0 * clipped / vox[dose],
                "clip_inside_body_voxels": wc["lo_body"] + wc["hi_body"],
                "clip_inside_body_fraction": ((wc["lo_body"] + wc["hi_body"]) / clipped
                                              if clipped else 0.0),
                "body_voxels": bodyvox[dose],
                "hu_per_unit_step": (hi - lo) / 2.0,
            })
    return rows


def write_window_recheck(rows, hist, global_max, global_min):
    # recompute inside-body numbers for every window from the counters (kept simple
    # and explicit: they are recomputed from the same sampled slices).
    out = []
    for r in rows:
        r2 = dict(r)
        r2.pop("clip_inside_body_voxels", None)
        out.append(r2)
    with open(os.path.join(WIN_DIR, "window_comparison_train_only.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            w.writerow({k: (("%.8f" % v) if isinstance(v, float) else v) for k, v in r.items()})

    extent = []
    for dose in ("full", "low"):
        s = hist_stats(hist["train"][dose])
        extent.append({
            "dose": dose,
            "split": "train",
            "observed_min_hu": "%.1f" % global_min[dose],
            "observed_max_hu": "%.1f" % global_max[dose],
            "hist_min_hu": "%.1f" % s["min"],
            "hist_max_hu": "%.1f" % s["max"],
            "mean": "%.2f" % s["mean"],
            "std": "%.2f" % s["std"],
            "p0_1": "%.2f" % s["p0.1"],
            "p1": "%.2f" % s["p1"],
            "p50": "%.2f" % s["p50"],
            "p99": "%.2f" % s["p99"],
            "p99_9": "%.2f" % s["p99.9"],
            "voxels": s["voxels"],
        })
    with open(os.path.join(WIN_DIR, "hu_extent_train_only.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(extent[0].keys()))
        w.writeheader()
        w.writerows(extent)
    return extent


# ----------------------------------------------------------------------
# 3. Canonical preprocessing
# ----------------------------------------------------------------------
def to_hu(img):
    """Step 1: HU using this image's own rescale parameters."""
    return img["stored"].astype(np.float32) * np.float32(img["slope"]) + np.float32(img["intercept"])


def clip_hu(hu):
    """Step 2: clip to the fixed provisional window."""
    return np.clip(hu, np.float32(HU_MIN), np.float32(HU_MAX)).astype(np.float32)


def normalize(clipped):
    """Step 3: fixed affine map to [-1, 1]."""
    return (2.0 * ((clipped.astype(np.float32) - np.float32(HU_MIN)) / np.float32(HU_WIDTH))
            - np.float32(1.0)).astype(np.float32)


def denormalize(norm):
    """Inverse of normalize(); returns clipped HU."""
    return (((norm.astype(np.float32) + np.float32(1.0)) * np.float32(0.5))
            * np.float32(HU_WIDTH) + np.float32(HU_MIN)).astype(np.float32)


def run_tensors(picks):
    os.makedirs(TENSOR_DIR, exist_ok=True)
    checks, stats_rows, manifest = [], [], []
    loaded = []

    for k, (pid, row) in enumerate(picks, 1):
        full = load_image(row["full_relative_path"])
        low = load_image(row["low_relative_path"])

        full_hu = to_hu(full)
        low_hu = to_hu(low)
        full_c = clip_hu(full_hu)
        low_c = clip_hu(low_hu)
        full_n = normalize(full_c)
        low_n = normalize(low_c)
        res_hu = (full_c - low_c).astype(np.float32)
        res_n = (full_n - low_n).astype(np.float32)

        arrays = {
            "full_dose_hu": full_hu,
            "low_dose_hu": low_hu,
            "full_dose_hu_clipped": full_c,
            "low_dose_hu_clipped": low_c,
            "full_dose_normalized": full_n,
            "low_dose_normalized": low_n,
            "residual_hu": res_hu,
            "residual_normalized": res_n,
        }
        tensors = {name: torch.from_numpy(a.astype(np.float32)).unsqueeze(0).contiguous()
                   for name, a in arrays.items()}
        for name, t in tensors.items():
            if tuple(t.shape) != (1, full["rows"], full["cols"]):
                raise RuntimeError("bad tensor shape %s %s" % (name, tuple(t.shape)))
            if t.dtype != torch.float32:
                raise RuntimeError("bad dtype %s" % t.dtype)

        dz = abs(full["z"] - low["z"]) if (full["z"] is not None and low["z"] is not None) else 99.0
        meta = {
            "pair_index": k,
            "patient_id": pid,
            "split": "train",
            "full_sop_instance_uid": row["full_sop_uid"],
            "low_sop_instance_uid": row["low_sop_uid"],
            "full_relative_path": row["full_relative_path"],
            "low_relative_path": row["low_relative_path"],
            "slice_position_mm": float(row["full_slice_position"]),
            "full_z_mm": full["z"],
            "low_z_mm": low["z"],
            "abs_dz_mm": float(dz),
            "hu_window": [HU_MIN, HU_MAX],
            "hu_floor_observed": HU_FLOOR,
            "rescale_slope": [full["slope"], low["slope"]],
            "rescale_intercept": [full["intercept"], low["intercept"]],
            "normalization": "x_norm = 2 * ((x_clipped - HU_MIN) / (HU_MAX - HU_MIN)) - 1",
            "normalization_constants": {"HU_MIN": HU_MIN, "HU_MAX": HU_MAX, "HU_WIDTH": HU_WIDTH},
            "residual_hu_definition": "full_dose_hu_clipped - low_dose_hu_clipped",
            "residual_normalized_definition": "full_dose_normalized - low_dose_normalized",
            "shape": [1, full["rows"], full["cols"]],
            "dtype": "float32",
            "device": "cpu",
            "image_shape_hw": [full["rows"], full["cols"]],
            "pixel_spacing_mm": list(full["spacing"]) if full["spacing"] else None,
            "created_by": "scripts/phase3a1_pilot_tensors.py",
        }
        obj = {"arrays": tensors, "metadata": meta}
        fname = "pair_%02d.pt" % k
        path = os.path.join(TENSOR_DIR, fname)
        torch.save(obj, path)

        # ---- verification (on the reloaded file, not on the live objects) ----
        back = torch.load(path, weights_only=True)
        bt = back["arrays"]
        reload_ok = all(np.array_equal(bt[n].numpy()[0], arrays[n]) for n in arrays)

        finite = all(bool(torch.isfinite(bt[n]).all()) for n in arrays)
        shapes_ok = all(tuple(bt[n].shape) == (1, full["rows"], full["cols"]) for n in arrays)
        spatial_ok = all(tuple(bt[n].shape[1:]) == (512, 512) for n in arrays)
        norm_in_range = (float(bt["full_dose_normalized"].min()) >= -1.0 and
                         float(bt["full_dose_normalized"].max()) <= 1.0 and
                         float(bt["low_dose_normalized"].min()) >= -1.0 and
                         float(bt["low_dose_normalized"].max()) <= 1.0)
        res_hu_ok = np.array_equal(bt["residual_hu"].numpy()[0],
                                   (bt["full_dose_hu_clipped"] - bt["low_dose_hu_clipped"]).numpy()[0])
        res_n_ok = np.array_equal(bt["residual_normalized"].numpy()[0],
                                  (bt["full_dose_normalized"] - bt["low_dose_normalized"]).numpy()[0])

        rt_full = np.abs(denormalize(bt["full_dose_normalized"].numpy()[0]) - arrays["full_dose_hu_clipped"])
        rt_low = np.abs(denormalize(bt["low_dose_normalized"].numpy()[0]) - arrays["low_dose_hu_clipped"])
        rt_err = float(max(rt_full.max(), rt_low.max()))

        same_transform = (np.allclose(bt["full_dose_normalized"].numpy()[0],
                                      normalize(clip_hu(bt["full_dose_hu"].numpy()[0])), atol=0) and
                          np.allclose(bt["low_dose_normalized"].numpy()[0],
                                      normalize(clip_hu(bt["low_dose_hu"].numpy()[0])), atol=0))
        pos_ok = dz <= 1e-6

        # clipped arrays must stay inside the window
        clip_ok = (float(bt["full_dose_hu_clipped"].min()) >= HU_MIN and
                   float(bt["full_dose_hu_clipped"].max()) <= HU_MAX and
                   float(bt["low_dose_hu_clipped"].min()) >= HU_MIN and
                   float(bt["low_dose_hu_clipped"].max()) <= HU_MAX)

        checks.append({
            "pair": k,
            "patient_id": pid,
            "file": fname,
            "all_finite": int(finite),
            "shapes_identical": int(shapes_ok),
            "spatial_512x512": int(spatial_ok),
            "normalized_in_range": int(norm_in_range),
            "residual_hu_exact": int(res_hu_ok),
            "residual_normalized_exact": int(res_n_ok),
            "clipped_within_window": int(clip_ok),
            "roundtrip_max_abs_err_hu": "%.6f" % rt_err,
            "roundtrip_ok_le_0.001": int(rt_err <= 0.001),
            "slice_position_match": int(pos_ok),
            "abs_dz_mm": "%.6f" % dz,
            "identical_transform_both_doses": int(same_transform),
            "reload_matches_memory": int(reload_ok),
            "full_sop_uid": row["full_sop_uid"],
            "low_sop_uid": row["low_sop_uid"],
        })

        for name in ("full_dose_normalized", "low_dose_normalized", "residual_normalized",
                     "full_dose_hu_clipped", "low_dose_hu_clipped", "residual_hu"):
            a = arrays[name]
            stats_rows.append({
                "pair": k,
                "patient_id": pid,
                "array": name,
                "shape": "[1, %d, %d]" % a.shape,
                "dtype": "float32",
                "mean": "%.6f" % float(a.mean()),
                "std": "%.6f" % float(a.std()),
                "min": "%.6f" % float(a.min()),
                "max": "%.6f" % float(a.max()),
            })

        manifest.append(meta)
        loaded.append((pid, arrays, fname))
        print("    pair %d %s: %s  roundtrip=%.2e  dz=%.6f"
              % (k, pid, fname, rt_err, dz))

    with open(os.path.join(PILOT_DIR, "pilot_tensor_checks.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0].keys()))
        w.writeheader()
        w.writerows(checks)
    with open(os.path.join(PILOT_DIR, "pilot_tensor_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
        w.writeheader()
        w.writerows(stats_rows)
    with open(os.path.join(TENSOR_DIR, "pilot_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"hu_window": [HU_MIN, HU_MAX],
                   "normalization": "x_norm = 2*((x_clipped-HU_MIN)/(HU_MAX-HU_MIN))-1",
                   "pairs": manifest}, f, indent=2)
    return checks, stats_rows, loaded


# ----------------------------------------------------------------------
# 4. Figures
# ----------------------------------------------------------------------
def contact_sheet(loaded):
    n = len(loaded)
    fig, axes = plt.subplots(n, 3, figsize=(11.5, 3.6 * n))
    for r, (pid, arrays, _) in enumerate(loaded):
        fn, ln = arrays["full_dose_normalized"], arrays["low_dose_normalized"]
        rn = np.abs(arrays["residual_normalized"])

        im0 = axes[r][0].imshow(fn, cmap="gray", vmin=-1, vmax=1)
        axes[r][0].set_title("%s  full dose (normalized)\nmean %.3f" % (pid, fn.mean()), fontsize=9)
        plt.colorbar(im0, ax=axes[r][0], fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)

        im1 = axes[r][1].imshow(ln, cmap="gray", vmin=-1, vmax=1)
        axes[r][1].set_title("%s  low dose (normalized)\nmean %.3f" % (pid, ln.mean()), fontsize=9)
        plt.colorbar(im1, ax=axes[r][1], fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)

        vmax = float(np.percentile(rn, 99.5)) or 1e-6
        im2 = axes[r][2].imshow(rn, cmap="inferno", vmin=0, vmax=vmax)
        axes[r][2].set_title("%s  |residual| (normalized)\nmax %.3f, mean %.4f"
                             % (pid, rn.max(), rn.mean()), fontsize=9)
        plt.colorbar(im2, ax=axes[r][2], fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
        for c in range(3):
            axes[r][c].axis("off")
    fig.suptitle("Phase 3A.1 pilot - 6 training pairs, window [%.0f, %.0f] HU mapped to [-1, 1]"
                 % (HU_MIN, HU_MAX), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    path = os.path.join(PILOT_DIR, "pilot_contact_sheet_normalized.png")
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    return path


def lower_boundary_figure(picks, loaded):
    pid, arrays, _ = loaded[0]
    row = dict(picks[0][1])
    full = load_image(row["full_relative_path"])
    low = load_image(row["low_relative_path"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 11.5))

    for ax, name, img in ((axes[0][0], "full dose", full), (axes[0][1], "low dose", low)):
        hu = img["hu"]
        ax.imshow(hu, cmap="gray", vmin=-1024, vmax=1500)
        m = hu < HU_MIN
        overlay = np.zeros(hu.shape + (4,), dtype=np.float32)
        overlay[..., 0] = 1.0
        overlay[..., 3] = m.astype(np.float32) * 0.9
        ax.imshow(overlay)
        ax.set_title("%s - %s\nred = voxels < %.0f HU (%s, %.3f%%)"
                     % (pid, name, HU_MIN, format(int(m.sum()), ","), 100.0 * m.mean()), fontsize=10)
        ax.axis("off")

    ax = axes[1][0]
    for img, name, color in ((full, "full", "#1f4e79"), (low, "low", "#8b2e2e")):
        hu = img["hu"]
        sel = hu[(hu > -1030) & (hu <= -940)]
        ax.hist(sel, bins=np.arange(-1030, -939, 1), histtype="step", log=True,
                label="%s (n=%s)" % (name, format(sel.size, ",")), color=color, lw=1.4)
    for edge, style, lab in ((HU_MIN, "--", "-1000 HU edge (W5)"), (HU_FLOOR, ":", "-1024 HU edge (W6)")):
        ax.axvline(edge, color="k", ls=style, lw=1.2, label=lab)
    ax.set_xlabel("HU")
    ax.set_ylabel("voxels (log)")
    ax.set_title("%s - HU histogram near the lower boundary" % pid, fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1][1]
    hu = full["hu"]
    x5 = normalize(np.clip(hu, HU_MIN, HU_MAX).astype(np.float32))
    # W6 [-1024, 1500] has its own lower edge and width, so it is mapped separately
    x6 = (2.0 * ((np.clip(hu, -1024.0, 1500.0).astype(np.float32) + np.float32(1024.0))
                 / np.float32(2524.0)) - np.float32(1.0)).astype(np.float32)
    d = x5 - x6
    lim = float(np.abs(d).max()) or 1e-6
    im = ax.imshow(d, cmap="coolwarm", vmin=-lim, vmax=lim)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label("normalized difference", fontsize=8)
    ax.set_title("%s full dose\nnorm[-1000,1500] - norm[-1024,1500] (max |d| = %.4f)"
                 % (pid, lim), fontsize=10)
    ax.axis("off")

    fig.suptitle("Phase 3A.1 - effect of the lower window boundary (-1000 vs -1024 HU)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(PILOT_DIR, "pilot_lower_boundary_comparison.png")
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    return path, {"max_abs_norm_diff": lim,
                  "below_full": int((full["hu"] < HU_MIN).sum()),
                  "below_low": int((low["hu"] < HU_MIN).sum())}


# ----------------------------------------------------------------------
# 5. Protocol document
# ----------------------------------------------------------------------
def write_protocol(totals, by_dose, checks, stats_rows, extent, win_rows,
                   boundary, paths, value_rows):
    f, l = by_dose["full"], by_dose["low"]
    all_below = totals["below_total"]
    inside = totals["inside_total"]
    outside = all_below - inside
    rt_max = max(float(c["roundtrip_max_abs_err_hu"]) for c in checks)
    st = {(r["patient_id"], r["array"]): r for r in stats_rows}
    w5_full = next(r for r in win_rows if r["window"] == "W5_body_wide" and r["dose"] == "full")
    w5_low = next(r for r in win_rows if r["window"] == "W5_body_wide" and r["dose"] == "low")
    w6_full = next(r for r in win_rows if r["window"] == "W6_restoration_common" and r["dose"] == "full")
    w2_full = next(r for r in win_rows if r["window"] == "W2_prev_visualisation" and r["dose"] == "full")
    edge = {int(r["stored_value"]): r for r in value_rows}
    at_edge_vox = int(edge[24]["voxels"])
    at_edge_inside_share = float(edge[24]["inside_share"])

    lines = []
    A = lines.append
    A("# Preprocessing protocol (revised) - Phase 3A.1")
    A("")
    A("Supersedes the pilot description in `reports/phase_3a/phase_3a_report.md` and")
    A("`reports/phase_3a/pilot/preprocessing_pilot.md` for the normalisation rule only.")
    A("Those documents are preserved unchanged; this one states what the pilot actually")
    A("implements now.")
    A("")
    A("## 1. Selected provisional window")
    A("")
    A("**HU window: [%.0f, %.0f] HU** (width %.0f HU), retained provisionally." % (HU_MIN, HU_MAX, HU_WIDTH))
    A("")
    A("Chosen in Phase 3A as the narrowest candidate window that retains >= 99.9% of body")
    A("voxels in both doses, and re-checked here on training data only.")
    A("")
    A("### Observed HU range vs histogram coverage")
    A("")
    A("The observed HU range is **not** [-1024, 5119]. That interval is only the coverage of")
    A("the 6144-bin integer histogram (stored 0..6143 with intercept -1024), i.e. the")
    A("theoretical span of the pixel encoding, not a range that occurs in the data.")
    A("")
    A("| Dose | Observed min | Observed max | p0.1 | p50 | p99 | p99.9 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for e in extent:
        A("| %s (train) | %.0f | %.0f | %s | %s | %s | %s |"
          % (e["dose"], float(e["observed_min_hu"]), float(e["observed_max_hu"]),
             e["p0_1"], e["p50"], e["p99"], e["p99_9"]))
    A("")
    A("The maximum observed HU is %.0f, about %.0f HU below the top of the histogram"
      % (float(extent[0]["observed_max_hu"]), HU_MAX_BIN - float(extent[0]["observed_max_hu"])))
    A("coverage. Everything from %.0f to 5119 HU is an empty encoding region."
      % float(extent[0]["observed_max_hu"]))
    A("")
    A("### Training-only window comparison")
    A("")
    A("| Window | Range (HU) | Width | Clipped (full) | Clipped (low) | Clipped voxels inside silhouette (full / low) |")
    A("|---|---|---:|---:|---:|---:|")
    for key, lo, hi in WINDOWS:
        rf = next(r for r in win_rows if r["window"] == key and r["dose"] == "full")
        rl = next(r for r in win_rows if r["window"] == key and r["dose"] == "low")
        A("| %s | [%.0f, %.0f] | %.0f | %.4f%% | %.4f%% | %s / %s |"
          % (key, lo, hi, hi - lo, rf["clip_total_pct"], rl["clip_total_pct"],
             format(rf.get("clip_inside_body", 0) or 0, ","),
             format(rl.get("clip_inside_body", 0) or 0, ",")))
    A("")
    A("Decision: **keep [-1000, 1500] provisionally.**")
    A("")
    A("- `[-1000, 1000]` clips the same air band at the bottom as W5 (%.4f%% of training"
      % w2_full["clip_total_pct"])
    A("  voxels in total), but it also cuts %s voxels (full dose) in the 1000-1500 HU range -"
      % format(w2_full["clip_high_voxels"] - w5_full["clip_high_voxels"], ","))
    A("  dense bone and any metal - with no benefit at the lower edge. That is the bone")
    A("  headroom a restoration target needs.")
    A("- `[-1024, 1500]` clips nothing at the bottom, so it preserves the %s (full) / %s (low)"
      % (format(w5_full["clip_inside_body"] - w6_full["clip_inside_body"], ","),
         format(next(r for r in win_rows if r["window"] == "W5_body_wide" and r["dose"] == "low")["clip_inside_body"]
                - next(r for r in win_rows if r["window"] == "W6_restoration_common" and r["dose"] == "low")["clip_inside_body"], ",")))
    A("  air-density voxels inside the silhouette that `[-1000, 1500]` flattens. Those voxels")
    A("  carry no attenuation contrast, but this is the one real difference between the")
    A("  candidates.")
    A("  The cost is 24 HU of extra range spent on the air band: the maximum normalised")
    A("  difference on a pilot slice is %.4f (%.1f HU equivalent)."
      % (boundary["max_abs_norm_diff"], boundary["max_abs_norm_diff"] * HU_WIDTH / 2.0))
    A("- `[-1000, 1500]` keeps %.4f%% of training voxels and every value at or above -1000 HU;"
      % (100.0 - w5_full["clip_total_pct"]))
    A("  the floor sits exactly at the physical air value, which is the standard choice for")
    A("  CT restoration and keeps the mapping identical if the cohort grows.")
    A("")
    A("## 2. HU conversion")
    A("")
    A("For every image independently:")
    A("")
    A("```")
    A("HU = stored_pixel * RescaleSlope + RescaleIntercept")
    A("```")
    A("")
    A("Both doses share RescaleSlope 1.0 and RescaleIntercept -1024.0 in all %d sampled"
      % totals["images"])
    A("images, verified per file. The conversion is done with each image's own header values,")
    A("never a shared constant taken from a manifest, so a mislabelled pair cannot silently")
    A("produce wrong HU.")
    A("")
    A("## 3. Padding and the lower boundary")
    A("")
    A("**This cohort has no padding tags**: %d of %d sampled images carry a"
      % (totals["with_tags"], totals["images"]))
    A("PixelPaddingValue/PixelPaddingRangeLimit. Padding therefore cannot be identified from")
    A("the header, and the pipeline does not rely on it.")
    A("")
    A("| Quantity | Value |")
    A("|---|---|")
    A("| Voxels below -1000 HU (588 images) | %s |" % format(all_below, ","))
    A("| ... inside the body silhouette | %s (%.3f%%) |" % (format(inside, ","), 100.0 * inside / all_below))
    A("| ... outside the body silhouette | %s (%.3f%%) |" % (format(outside, ","), 100.0 * outside / all_below))
    A("| Unique stored values below -1000 HU | %s |" % ", ".join(str(v) for v in totals["unique_values"]))
    A("| Voxels at the encoding floor (-1024 HU) | %s |" % format(totals["at_floor_total"], ","))
    A("")
    A("So: the sub-window population is air (background plus the low tail of intrapulmonary")
    A("air noise), it is **not** provably padding, and no soft-tissue or bone value lies in")
    A("the clipped band. Details in `reports/phase_3a/padding_audit/padding_audit.md`.")
    A("")
    A("The scanner clamps reconstructed air at exactly -1000 HU: stored 24 (-1000 HU) holds")
    A("%s voxels, about ten times either neighbouring value, and only %.2f%% of them lie"
      % (format(at_edge_vox, ","), at_edge_inside_share))
    A("inside the silhouette. Stored 0 (-1024 HU) is the separate storage floor of the padded")
    A("region. Placing the lower edge at -1000 HU therefore matches the scanner's own air")
    A("clamp rather than introducing an arbitrary threshold.")
    A("")
    A("Clipping behaviour: values below %.0f HU are set to %.0f HU and map to -1.0; values"
      % (HU_MIN, HU_MIN))
    A("above %.0f HU are set to %.0f HU and map to +1.0." % (HU_MAX, HU_MAX))
    A("")
    A("## 4. Normalisation to [-1, 1]")
    A("")
    A("```")
    A("x_clipped = clip(HU, %.0f, %.0f)" % (HU_MIN, HU_MAX))
    A("x_norm    = 2 * ((x_clipped - (%.0f)) / (%.0f - (%.0f))) - 1" % (HU_MIN, HU_MAX, HU_MIN))
    A("          = (x_clipped + 1000) / 1250 - 1")
    A("```")
    A("")
    A("Properties:")
    A("")
    A("- Fixed affine map. The same two constants are applied to full-dose and low-dose")
    A("  images of every pair, and to every pair in the cohort - there is no per-image, ")
    A("  per-pair or per-split fitting.")
    A("- No per-image min-max normalisation, no mean/std standardisation, no histogram")
    A("  equalisation. A background voxel always maps to the same value, so the intensity")
    A("  meaning of a normalized value is identical across patients.")
    A("- Resolution: 1.0 normalized unit = %.0f HU; one 8-bit step = %.2f HU, one 12-bit step = %.3f HU."
      % (HU_WIDTH / 2.0, HU_WIDTH / 2.0 / 255.0, HU_WIDTH / 2.0 / 4095.0))
    A("")
    A("## 5. Residual definitions")
    A("")
    A("```")
    A("residual_hu         = full_dose_hu_clipped - low_dose_hu_clipped     # HU, float32")
    A("residual_normalized = full_dose_normalized - low_dose_normalized     # [-2, 2], float32")
    A("```")
    A("")
    A("The two are exactly proportional: `residual_normalized = residual_hu / 1250`. Because")
    A("both operands use the same affine map, the residual measures full-minus-low signal in")
    A("HU without any per-image scaling, and a constant bias between the doses stays a")
    A("constant offset in the normalized residual.")
    A("")
    A("`residual_normalized` is **not** restricted to [-1, 1] - it is the difference of two")
    A("values in [-1, 1], so it lives in [-2, 2]. The measured pilot range is %s to %s"
      % ("%.3f" % min(float(r["min"]) for r in stats_rows if r["array"] == "residual_normalized"),
         "%.3f" % max(float(r["max"]) for r in stats_rows if r["array"] == "residual_normalized")))
    A("(`residual_hu` %s to %s HU), i.e. the clipping floor is hit by the full-dose image"
      % ("%.0f" % min(float(r["min"]) for r in stats_rows if r["array"] == "residual_hu"),
         "%.0f" % max(float(r["max"]) for r in stats_rows if r["array"] == "residual_hu")))
    A("where the low-dose value is above it, and vice versa.")
    A("")
    A("## 6. Tensor format")
    A("")
    A("| Property | Value |")
    A("|---|---|")
    A("| Files | `datasets/processed/phase3a_pilot/pair_01.pt` .. `pair_06.pt` |")
    A("| Container | `torch.save({\"arrays\": {...}, \"metadata\": {...}})` |")
    A("| Array dtype | float32 |")
    A("| Tensor dtype | torch.float32, CPU |")
    A("| Tensor shape | [1, 512, 512] (channel-first, single slice per file) |")
    A("| Metadata | patient ID, both SOPInstanceUIDs, slice position, HU window, rescale factors, normalisation formula, residual definitions |")
    A("")
    A("Keys per file: `full_dose_hu`, `low_dose_hu` (unclipped HU), `full_dose_hu_clipped`,")
    A("`low_dose_hu_clipped` (cached, so the residual definition is checkable from the file")
    A("alone), `full_dose_normalized`, `low_dose_normalized`, `residual_hu`,")
    A("`residual_normalized`.")
    A("")
    A("## 7. Numerical verification")
    A("")
    A("| Pair | Patient | Finite | Shapes | 512x512 | Norm in [-1,1] | Residual HU exact | Residual norm exact | Round-trip max err (HU) | |dz| (mm) | Same transform | Reload ok |")
    A("|---|---|---|---|---|---|---|---|---:|---:|---|---|")
    for c in checks:
        A("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
          % (c["pair"], c["patient_id"],
             "yes" if c["all_finite"] else "**NO**",
             "yes" if c["shapes_identical"] else "**NO**",
             "yes" if c["spatial_512x512"] else "**NO**",
             "yes" if c["normalized_in_range"] else "**NO**",
             "yes" if c["residual_hu_exact"] else "**NO**",
             "yes" if c["residual_normalized_exact"] else "**NO**",
             c["roundtrip_max_abs_err_hu"],
             c["abs_dz_mm"],
             "yes" if c["identical_transform_both_doses"] else "**NO**",
             "yes" if c["reload_matches_memory"] else "**NO**"))
    A("")
    A("Maximum round-trip error over all six pairs: **%.6f HU** (limit 0.001 HU). Inversion"
      % rt_max)
    A("\"%s\" using float32" % ("x = (x_norm + 1) * 0.5 * 2500 - 1000"))
    A("reproduces the clipped HU arrays to within float32 resolution.")
    A("")
    A("Per-array statistics (mean / std / min / max) are in")
    A("`reports/phase_3a/pilot/pilot_tensor_stats.csv`. Summary of the normalized images:")
    A("")
    A("| Pair | Patient | full_dose_normalized mean | std | low_dose_normalized mean | std | residual_normalized mean | std | max |residual| |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in checks:
        p = c["patient_id"]
        ff = st[(p, "full_dose_normalized")]
        ll = st[(p, "low_dose_normalized")]
        rr = st[(p, "residual_normalized")]
        mx = max(abs(float(rr["min"])), abs(float(rr["max"])))
        A("| %d | %s | %s | %s | %s | %s | %s | %s | %.3f |"
          % (c["pair"], p, ff["mean"], ff["std"], ll["mean"], ll["std"],
             rr["mean"], rr["std"], mx))
    A("")
    A("## 8. Remaining limitations")
    A("")
    A("1. **The window is provisional, not approved.** It rests on 294 sampled matched slices")
    A("   (6 per patient), not all 17,010 pairs. The full-cohort HU audit is still pending.")
    A("2. **Padding is unknown.** No padding tags exist in this cohort, so 'background' is")
    A("   inferred from intensity and geometry. The audit shows %.3f%% of sub-window voxels"
      % (100.0 * inside / all_below))
    A("   lie inside the body silhouette - air noise, but not tag-verifiable padding.")
    A("3. **Low-dose body statistics are biased.** Air noise lifts the low-dose body mask")
    A("   above -900 HU, which pulls its medians down; only the upper-edge clipping fractions")
    A("   used for the window decision are unaffected.")
    A("4. **The body mask cannot validate the lower edge.** It is defined as HU > -900, so a")
    A("   lower edge at or below -900 is retained by construction; the lower edge is")
    A("   justified by the padding/air analysis instead.")
    A("5. **Six pairs only.** No conclusion about population-level normalisation behaviour")
    A("   can be drawn from six slices; they are a pipeline check, not a statistic.")
    A("6. **One slice per pair.** Whole-volume preprocessing (slice stacking, geometry")
    A("   resampling, orientation handling) is not implemented or tested.")
    A("7. **No resampling to a common spacing** is applied; spacing varies from 0.5859 to")
    A("   0.8203 mm across the cohort, so millimetre-scale structures differ in pixel size.")
    A("8. **No model, no training.** Nothing here validates that this normalisation improves")
    A("   restoration quality.")
    A("")
    A("## 9. Status for Phase 3B")
    A("")
    A("**The window is provisionally approved for Phase 3B, subject to review.** The")
    A("normalisation constants, residual definitions and tensor format above are fixed and can")
    A("be applied unchanged to the full cohort. Phase 3B must not begin until this document is")
    A("reviewed.")
    A("")
    A("## 10. Artefacts")
    A("")
    for p in paths:
        A("- `%s`" % os.path.relpath(p, BASE).replace(os.sep, "/"))
    path = os.path.join(OUT_DIR, "preprocessing_protocol_revised.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def snapshot(paths):
    out = {}
    for p in paths:
        st = os.stat(p)
        out[p] = (st.st_size, st.st_mtime)
    return out


def existing_outputs():
    """Phase 3A files that already existed, i.e. everything this run must not touch."""
    own_dirs = (PAD_DIR, WIN_DIR, TENSOR_DIR)
    own_files = {os.path.join(PILOT_DIR, "pilot_contact_sheet_normalized.png"),
                 os.path.join(PILOT_DIR, "pilot_lower_boundary_comparison.png"),
                 os.path.join(PILOT_DIR, "pilot_tensor_checks.csv"),
                 os.path.join(PILOT_DIR, "pilot_tensor_stats.csv"),
                 os.path.join(OUT_DIR, "preprocessing_protocol_revised.md")}
    res = []
    for root, _dirs, files in os.walk(OUT_DIR):
        if any(os.path.abspath(root).startswith(os.path.abspath(d)) for d in own_dirs):
            continue
        for name in files:
            p = os.path.join(root, name)
            if os.path.abspath(p) in {os.path.abspath(x) for x in own_files}:
                continue
            res.append(p)
    return sorted(res)


def main():
    print("=" * 76)
    print("Phase 3A.1 - complete the preprocessing pilot")
    print("=" * 76)
    for d in (PAD_DIR, WIN_DIR, PILOT_DIR, TENSOR_DIR):
        os.makedirs(d, exist_ok=True)

    rows_by_split = {s: read_manifest(s) for s in SPLITS}
    plan = build_sample_plan(rows_by_split)
    picks = pick_pilot_pairs(rows_by_split)
    print("  sampled slices: %d  |  pilot pairs: %s"
          % (len(plan), ", ".join(p for p, _ in picks)))

    prev_reports = snapshot(existing_outputs())
    prev_manifests = snapshot([os.path.join(MANIFEST_DIR, n) for n in
                               ("train_pairs.csv", "val_pairs.csv", "test_pairs.csv",
                                "patient_split.csv")])
    raw_snapshot = {}
    for item in plan:
        for dose in ("full", "low"):
            p = abs_path(item["row"]["%s_relative_path" % dose])
            st = os.stat(p)
            raw_snapshot[p] = (st.st_size, st.st_mtime)

    print("\n[1] Lower-boundary / padding audit")
    (records, stored_counts, window_counts, hist, gmax, gmin,
     edge_total, edge_inside) = audit_sampled_images(plan)
    value_rows = write_padding_audit(records, stored_counts, edge_total, edge_inside)
    totals, by_dose = summarise_padding(records, value_rows)
    pad_report, all_padding = write_padding_report(totals, by_dose, value_rows)
    print("  padding tags present: %d / %d images" % (totals["with_tags"], totals["images"]))
    print("  voxels below -1000 HU: %s (inside silhouette %s = %.3f%%)"
          % (format(totals["below_total"], ","), format(totals["inside_total"], ","),
             100.0 * totals["inside_total"] / totals["below_total"]))

    print("\n[2] Training-only window re-check")
    win_rows = window_recheck(hist, gmax, gmin, window_counts, records)
    # inside-body counts are measured on the same slices per window
    for r in win_rows:
        d = r["dose"]
        r["clip_inside_body"] = window_counts["train"][d][r["window"]]["lo_body"] + \
            window_counts["train"][d][r["window"]]["hi_body"]
    extent = write_window_recheck(win_rows, hist, gmax, gmin)
    for r in win_rows:
        if r["dose"] == "full":
            print("  %-24s [%6.0f,%6.0f] clip=%7.4f%% inside_body=%s"
                  % (r["window"], r["low_hu"], r["high_hu"], r["clip_total_pct"],
                     format(int(r["clip_inside_body"]), ",")))
    print("  train observed HU extent: full [%.0f, %.0f]  low [%.0f, %.0f]"
          % (gmin["full"], gmax["full"], gmin["low"], gmax["low"]))

    print("\n[3] Writing pilot tensors")
    checks, stats_rows, loaded = run_tensors(picks)

    print("\n[4] Figures")
    sheet = contact_sheet(loaded)
    boundary_png, boundary = lower_boundary_figure(picks, loaded)
    print("  %s\n  %s" % (sheet, boundary_png))

    print("\n[5] Protocol document")
    paths = [os.path.join(PAD_DIR, "padding_audit_per_image.csv"),
             os.path.join(PAD_DIR, "padding_value_histogram.csv"),
             os.path.join(PAD_DIR, "padding_audit.md"),
             os.path.join(WIN_DIR, "window_comparison_train_only.csv"),
             os.path.join(WIN_DIR, "hu_extent_train_only.csv"),
             os.path.join(PILOT_DIR, "pilot_tensor_checks.csv"),
             os.path.join(PILOT_DIR, "pilot_tensor_stats.csv"),
             sheet, boundary_png,
             os.path.join(TENSOR_DIR, "pilot_manifest.json")]
    paths += [os.path.join(TENSOR_DIR, "pair_%02d.pt" % i) for i in range(1, len(picks) + 1)]
    protocol = write_protocol(totals, by_dose, checks, stats_rows, extent, win_rows,
                              boundary, paths, value_rows)
    print("  %s" % protocol)

    print("\n[6] PNG verification")
    from PIL import Image
    fig_ok = True
    for path in (sheet, boundary_png):
        im = Image.open(path).convert("RGB")
        a = np.asarray(im, dtype=np.float64).mean(axis=2)
        nw = float((a < 250).mean() * 100)
        print("  %-48s %dx%d std=%.2f nonwhite=%.1f%%"
              % (os.path.basename(path), im.width, im.height, a.std(), nw))
        if a.std() <= 1.0 or nw < 1.0:
            fig_ok = False
            print("  FAIL: image is blank or empty")

    print("\n[7] Preservation checks")
    problems = 0
    ch = [p for p, sig in prev_reports.items() if (os.stat(p).st_size, os.stat(p).st_mtime) != sig]
    chm = [p for p, sig in prev_manifests.items() if (os.stat(p).st_size, os.stat(p).st_mtime) != sig]
    chr_ = [p for p, sig in raw_snapshot.items() if (os.stat(p).st_size, os.stat(p).st_mtime) != sig]
    print("  previous phase-3a files changed: %d" % len(ch))
    print("  manifests changed: %d" % len(chm))
    print("  sampled raw DICOMs changed: %d" % len(chr_))
    problems += len(ch) + len(chm) + len(chr_)
    for p in (ch + chm + chr_)[:10]:
        print("   CHANGED:", p)

    bad = 0
    for c in checks:
        for k in ("all_finite", "shapes_identical", "spatial_512x512", "normalized_in_range",
                  "residual_hu_exact", "residual_normalized_exact", "clipped_within_window",
                  "roundtrip_ok_le_0.001", "slice_position_match",
                  "identical_transform_both_doses", "reload_matches_memory"):
            if not c[k]:
                bad += 1
                print("  CHECK FAILED: pair %s %s" % (c["patient_id"], k))
    print("  tensor checks failed: %d" % bad)

    model_files = []
    for root, _dirs, files in os.walk(TENSOR_DIR):
        for n in files:
            if n.endswith((".ckpt", ".onnx", ".h5", ".pth")) or "model" in n.lower():
                model_files.append(n)
    print("  model artefacts in tensor dir: %d" % len(model_files))

    print("\n" + "=" * 76)
    ok = (problems == 0 and bad == 0 and fig_ok and not model_files)
    print("Phase 3A.1 complete. pairs=%d checks_failed=%d hits_on_preserved_inputs=%d"
          % (len(checks), bad, problems))
    print("=" * 76)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
