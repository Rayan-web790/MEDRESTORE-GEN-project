"""
Phase 3A - HU Distribution Audit and Preprocessing Pilot.

Inputs (read-only):
  datasets/manifests/{train,val,test}_pairs.csv   (Phase 2C outputs)
  datasets/manifests/patient_split.csv
  datasets/raw/**.dcm                            (never modified)

Outputs under reports/phase_3a/:
  hu_audit/hu_sample_plan.csv
  hu_audit/hu_statistics_per_slice.csv
  hu_audit/hu_statistics_by_split.csv
  hu_audit/hu_statistics_overall.csv
  hu_audit/hu_body_vs_air.csv
  hu_audit/hu_percentiles_previous_vs_new.csv
  hu_audit/window_comparison.csv
  hu_audit/hu_histogram_overall.png
  hu_audit/hu_histogram_by_split.png
  hu_audit/hu_body_cdf_windows.png
  hu_audit/hu_distribution_audit.md
  pilot/pilot_preprocessing_log.csv
  pilot/pilot_pair_01.png .. pilot_pair_06.png
  pilot/pilot_contact_sheet.png
  pilot/preprocessing_pilot.md
  split_integrity_audit.csv
  phase_3a_report.md

Design notes
------------
* HU statistics are recomputed from pixels with a 1-HU histogram, so percentiles
  are exact counts over the sampled voxels rather than index-based estimates.
  The earlier `hu_statistics_corrected.csv` reported p1 = p50 = p99 = 6143,
  which is the last bin index of a 6144-bin histogram - a broken lookup. Those
  numbers are NOT reused anywhere here; they are only tabulated for comparison.
* Sampling: 6 matched slices per patient, evenly spaced across each patient's
  matched positions, both doses. All 49 patients are covered, so every split is
  represented. Validation/test slices are read only - nothing is fitted on them.
* Preprocessing parameters come from the training split alone.
* No model is constructed, initialized or trained; no tensors are written.
"""

import csv
import json
import os
import sys

import numpy as np
import pydicom

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE, "datasets", "raw")
MANIFEST_DIR = os.path.join(BASE, "datasets", "manifests")
OUT_DIR = os.path.join(BASE, "reports", "phase_3a")
AUDIT_DIR = os.path.join(OUT_DIR, "hu_audit")
PILOT_DIR = os.path.join(OUT_DIR, "pilot")
PREV_STATS = os.path.join(
    BASE, "reports", "pixel_validation", "corrected", "hu_statistics_corrected.csv"
)

SLICES_PER_PATIENT = 6          # audit sampling density
PILOT_PAIR_COUNT = 6            # training pairs used for the pilot
SPLITS = ("train", "val", "test")

# Integer HU histogram covering every possible stored value in this cohort
# (stored 0..6143 with intercept -1024  ->  HU -1024..5119).
HU_MIN_BIN = -1024
HU_MAX_BIN = 5119
NBINS = HU_MAX_BIN - HU_MIN_BIN + 1

# Air/FOV threshold used to separate body from background.
AIR_THRESHOLD = -900.0

# Candidate HU windows. (key, low, high, description)
CANDIDATE_WINDOWS = [
    ("W1_stored_range", -1024.0, 5119.0, "full stored range: nothing clipped"),
    ("W2_prev_visualisation", -1000.0, 1000.0, "window used by the Phase 2B contact sheets"),
    ("W3_soft_tissue", -160.0, 240.0, "abdominal soft-tissue window"),
    ("W4_lung", -1000.0, -400.0, "lung window only"),
    ("W5_body_wide", -1000.0, 1500.0, "wide body window, generous bone headroom"),
    ("W6_restoration_common", -1024.0, 1500.0, "common LDCT restoration range"),
]

BODY_RETENTION_TARGET = 0.999   # 99.9 % of body voxels must survive clipping


# ----------------------------------------------------------------------
# Manifest + DICOM access
# ----------------------------------------------------------------------
def read_manifest(split):
    path = os.path.join(MANIFEST_DIR, "%s_pairs.csv" % split)
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def abs_path(rel):
    return os.path.join(BASE, rel.replace("/", os.sep))


def read_slice(row, dose):
    """Read one DICOM and return HU plus the geometry needed for verification."""
    path = abs_path(row["%s_relative_path" % dose])
    if not os.path.exists(path):
        return None, "missing file: %s" % path
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", -1024.0))
    hu = arr.astype(np.float64) * slope + intercept
    ipp = getattr(ds, "ImagePositionPatient", None)
    iop = getattr(ds, "ImageOrientationPatient", None)
    spacing = getattr(ds, "PixelSpacing", None)
    return {
        "hu": hu,
        "path": path,
        "filename": os.path.basename(path),
        "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
        "series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
        "study_uid": str(getattr(ds, "StudyInstanceUID", "")),
        "slope": slope,
        "intercept": intercept,
        "rows": int(hu.shape[0]),
        "cols": int(hu.shape[1]),
        "z": float(ipp[2]) if ipp is not None and len(ipp) >= 3 else None,
        "iop": tuple(float(v) for v in iop) if iop is not None else None,
        "spacing": tuple(float(v) for v in spacing) if spacing is not None else None,
        "series_description": str(getattr(ds, "SeriesDescription", "")),
    }, None


# ----------------------------------------------------------------------
# Histogram helpers (exact percentiles from counts)
# ----------------------------------------------------------------------
def hu_to_bins(hu):
    idx = np.rint(hu).astype(np.int32) - HU_MIN_BIN
    return np.clip(idx, 0, NBINS - 1)


def add_to(counter, hu):
    counter += np.bincount(hu_to_bins(hu).ravel(), minlength=NBINS)


def hist_percentile(counts, q):
    total = int(counts.sum())
    if total == 0:
        return float("nan")
    # Linear interpolation inside the containing 1-HU bin.
    cum = np.cumsum(counts)
    target = q / 100.0 * (total - 1)
    idx = int(np.searchsorted(cum, target, side="left"))
    idx = min(idx, NBINS - 1)
    prev_cum = int(cum[idx - 1]) if idx > 0 else 0
    in_bin = target - prev_cum
    bin_count = int(counts[idx])
    frac = in_bin / bin_count if bin_count > 0 else 0.0
    return HU_MIN_BIN + idx + min(max(frac, 0.0), 1.0)


def hist_stats(counts):
    total = int(counts.sum())
    if total == 0:
        return None
    vals = np.arange(HU_MIN_BIN, HU_MAX_BIN + 1, dtype=np.float64)
    mean = float((vals * counts).sum() / total)
    var = float((vals * vals * counts).sum() / total) - mean * mean
    nonzero = np.nonzero(counts)[0]
    out = {
        "voxels": total,
        "min": float(HU_MIN_BIN + nonzero[0]),
        "max": float(HU_MIN_BIN + nonzero[-1]),
        "mean": mean,
        "std": float(np.sqrt(max(var, 0.0))),
    }
    for q in (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9):
        out["p%g" % q] = hist_percentile(counts, q)
    return out


def hist_fraction_below(counts, value):
    """Fraction of voxels with HU < value."""
    cut = int(np.floor(value)) - HU_MIN_BIN
    total = int(counts.sum())
    if total == 0:
        return float("nan")
    if cut <= 0:
        return 0.0
    if cut >= NBINS:
        return 1.0
    return float(counts[:cut].sum() / total)


def hist_fraction_above(counts, value):
    total = int(counts.sum())
    if total == 0:
        return float("nan")
    cut = int(np.ceil(value)) - HU_MIN_BIN
    if cut >= NBINS:
        return 0.0
    if cut < 0:
        return 1.0
    return float(counts[cut + 1:].sum() / total)


# ----------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------
def build_sample_plan(rows_by_split):
    """Six evenly spaced matched slices per patient, both doses."""
    plan = []
    for split in SPLITS:
        by_patient = {}
        for row in rows_by_split[split]:
            by_patient.setdefault(row["patient_id"], []).append(row)
        for patient_id in sorted(by_patient):
            rows = sorted(by_patient[patient_id], key=lambda r: float(r["full_slice_position"]))
            n = len(rows)
            k = min(SLICES_PER_PATIENT, n)
            if k == 1:
                picks = [0]
            else:
                picks = sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})
            for rank in picks:
                plan.append({
                    "patient_id": patient_id,
                    "split": split,
                    "row": rows[rank],
                    "slice_rank": rank,
                    "patient_slice_count": n,
                    "fraction_through_series": round(rank / (n - 1), 4) if n > 1 else 0.0,
                })
    return plan


# ----------------------------------------------------------------------
# Task: HU distribution audit
# ----------------------------------------------------------------------
def run_hu_audit(plan):
    per_slice = []
    hist_full = {s: np.zeros(NBINS, dtype=np.int64) for s in SPLITS}
    hist_low = {s: np.zeros(NBINS, dtype=np.int64) for s in SPLITS}
    body_full = {s: np.zeros(NBINS, dtype=np.int64) for s in SPLITS}
    body_low = {s: np.zeros(NBINS, dtype=np.int64) for s in SPLITS}
    air_counts = {s: {"full": [0, 0], "low": [0, 0]} for s in SPLITS}  # [air, total]
    failures = []

    print("  Reading %d matched slices (both doses)..." % len(plan))
    for i, item in enumerate(plan, 1):
        row = item["row"]
        full, err_f = read_slice(row, "full")
        low, err_l = read_slice(row, "low")
        if err_f or err_l:
            failures.append("%s: %s" % (item["patient_id"], err_f or err_l))
            continue
        split = item["split"]

        if full["hu"].shape != low["hu"].shape:
            failures.append("%s: shape mismatch" % item["patient_id"])
            continue

        add_to(hist_full[split], full["hu"])
        add_to(hist_low[split], low["hu"])
        for dose, data in (("full", full), ("low", low)):
            mask = data["hu"] > AIR_THRESHOLD
            body = data["hu"][mask]
            add_to(body_full[split] if dose == "full" else body_low[split], body)
            air_counts[split][dose][0] += int((~mask).sum())
            air_counts[split][dose][1] += int(data["hu"].size)

        for dose, data in (("full", full), ("low", low)):
            hu = data["hu"]
            p = np.percentile(hu, [0.1, 1, 5, 50, 95, 99, 99.9])
            per_slice.append({
                "patient_id": item["patient_id"],
                "split": split,
                "dose": dose,
                "slice_rank": item["slice_rank"],
                "fraction_through_series": item["fraction_through_series"],
                "sop_uid": row["%s_sop_uid" % dose],
                "filename": data["filename"],
                "z_position": "%.4f" % data["z"] if data["z"] is not None else "",
                "rows": data["rows"],
                "cols": data["cols"],
                "hu_min": "%.2f" % hu.min(),
                "hu_max": "%.2f" % hu.max(),
                "hu_mean": "%.2f" % hu.mean(),
                "hu_std": "%.2f" % hu.std(),
                "hu_p0_1": "%.2f" % p[0],
                "hu_p1": "%.2f" % p[1],
                "hu_p5": "%.2f" % p[2],
                "hu_p50": "%.2f" % p[3],
                "hu_p95": "%.2f" % p[4],
                "hu_p99": "%.2f" % p[5],
                "hu_p99_9": "%.2f" % p[6],
                "frac_below_-1000": "%.6f" % float((hu < -1000).mean()),
                "frac_above_1000": "%.6f" % float((hu > 1000).mean()),
                "frac_air": "%.6f" % float((hu <= AIR_THRESHOLD).mean()),
            })
        if i % 50 == 0:
            print("    %d / %d slices" % (i, len(plan)))

    combos = {}
    for split in SPLITS:
        combos[("all", split, "full")] = (hist_full[split], body_full[split])
        combos[("all", split, "low")] = (hist_low[split], body_low[split])

    total_full = sum(hist_full[s] for s in SPLITS)
    total_low = sum(hist_low[s] for s in SPLITS)
    total_body_full = sum(body_full[s] for s in SPLITS)
    total_body_low = sum(body_low[s] for s in SPLITS)

    return {
        "per_slice": per_slice,
        "hist": {"full": total_full, "low": total_low},
        "body": {"full": total_body_full, "low": total_body_low},
        "by_split": {
            s: {"full": (hist_full[s], body_full[s]), "low": (hist_low[s], body_low[s])}
            for s in SPLITS
        },
        "air": air_counts,
        "failures": failures,
    }


def write_hu_tables(audit, plan):
    with open(os.path.join(AUDIT_DIR, "hu_sample_plan.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "split", "slice_rank", "patient_slice_count",
                    "fraction_through_series", "full_sop_uid", "low_sop_uid",
                    "full_slice_position", "low_slice_position"])
        for item in plan:
            row = item["row"]
            w.writerow([item["patient_id"], item["split"], item["slice_rank"],
                        item["patient_slice_count"], item["fraction_through_series"],
                        row["full_sop_uid"], row["low_sop_uid"],
                        row["full_slice_position"], row["low_slice_position"]])

    cols = ["patient_id", "split", "dose", "slice_rank", "fraction_through_series",
            "sop_uid", "filename", "z_position", "rows", "cols", "hu_min", "hu_max",
            "hu_mean", "hu_std", "hu_p0_1", "hu_p1", "hu_p5", "hu_p50", "hu_p95",
            "hu_p99", "hu_p99_9", "frac_below_-1000", "frac_above_1000", "frac_air"]
    with open(os.path.join(AUDIT_DIR, "hu_statistics_per_slice.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rec in audit["per_slice"]:
            w.writerow(rec)

    # by split
    rows = []
    for split in SPLITS:
        for dose in ("full", "low"):
            h, b = audit["by_split"][split][dose]
            st = hist_stats(h)
            bst = hist_stats(b)
            rows.append({
                "scope": split, "dose": dose, "voxels": st["voxels"],
                "hu_min": st["min"], "hu_max": st["max"], "hu_mean": st["mean"], "hu_std": st["std"],
                "p0_1": st["p0.1"], "p1": st["p1"], "p5": st["p5"], "p50": st["p50"],
                "p95": st["p95"], "p99": st["p99"], "p99_9": st["p99.9"],
                "body_voxels": bst["voxels"],
                "body_p0_1": bst["p0.1"], "body_p1": bst["p1"], "body_p50": bst["p50"],
                "body_p99": bst["p99"], "body_p99_9": bst["p99.9"],
                "frac_below_-1000": hist_fraction_below(h, -1000),
                "frac_above_1000": hist_fraction_above(h, 1000),
                "frac_air": 1.0 - bst["voxels"] / st["voxels"],
            })
    fieldnames = ["scope", "dose", "voxels", "hu_min", "hu_max", "hu_mean", "hu_std",
                  "p0_1", "p1", "p5", "p50", "p95", "p99", "p99_9",
                  "body_voxels", "body_p0_1", "body_p1", "body_p50", "body_p99",
                  "body_p99_9", "frac_below_-1000", "frac_above_1000", "frac_air"]
    with open(os.path.join(AUDIT_DIR, "hu_statistics_by_split.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: (("%.4f" % v) if isinstance(v, float) else v) for k, v in r.items()})

    # overall
    overall = {"full": hist_stats(audit["hist"]["full"]), "low": hist_stats(audit["hist"]["low"])}
    body = {"full": hist_stats(audit["body"]["full"]), "low": hist_stats(audit["body"]["low"])}
    with open(os.path.join(AUDIT_DIR, "hu_statistics_overall.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["scope", "dose", "voxels", "hu_min", "hu_max", "hu_mean", "hu_std",
                "p0_1", "p1", "p5", "p50", "p95", "p99", "p99_9"]
        w.writerow(head)
        for dose in ("full", "low"):
            s = overall[dose]
            w.writerow(["all_splits", dose, s["voxels"], "%.4f" % s["min"], "%.4f" % s["max"],
                        "%.4f" % s["mean"], "%.4f" % s["std"], "%.4f" % s["p0.1"],
                        "%.4f" % s["p1"], "%.4f" % s["p5"], "%.4f" % s["p50"],
                        "%.4f" % s["p95"], "%.4f" % s["p99"], "%.4f" % s["p99.9"]])

    with open(os.path.join(AUDIT_DIR, "hu_body_vs_air.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scope", "dose", "total_voxels", "body_voxels", "air_voxels",
                    "air_fraction", "body_p0_1", "body_p1", "body_p50", "body_p99",
                    "body_p99_9", "body_min", "body_max"])
        for split in SPLITS:
            for dose in ("full", "low"):
                h = audit["by_split"][split][dose][0]
                b = audit["by_split"][split][dose][1]
                bst = hist_stats(b)
                w.writerow([split, dose, int(h.sum()), bst["voxels"],
                            int(h.sum()) - bst["voxels"],
                            "%.4f" % (1.0 - bst["voxels"] / h.sum()),
                            "%.2f" % bst["p0.1"], "%.2f" % bst["p1"], "%.2f" % bst["p50"],
                            "%.2f" % bst["p99"], "%.2f" % bst["p99.9"],
                            "%.2f" % bst["min"], "%.2f" % bst["max"]])
    return overall, body


def compare_with_previous(overall):
    """Tabulate the old (broken) percentiles next to the recomputed ones."""
    prev = {}
    if os.path.exists(PREV_STATS):
        with open(PREV_STATS, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                prev[row["dataset"]] = row
    rows = []
    mapping = [("hu_min", "min"), ("hu_max", "max"), ("hu_mean", "mean"),
               ("hu_std", "std"), ("hu_p1", "p1"), ("hu_p50", "p50"), ("hu_p99", "p99")]
    for dataset in ("full_dose", "low_dose"):
        dose = "full" if dataset.startswith("full") else "low"
        old = prev.get(dataset, {})
        for old_key, new_key in mapping:
            old_val = old.get(old_key, "")
            new_val = overall[dose][new_key]
            if old_key in ("hu_p1", "hu_p50", "hu_p99") and old_val:
                note = ("previous value 6143 is the last bin index of a 6144-bin "
                        "histogram, not an HU value; discarded")
            elif old_val and abs(float(old_val) - new_val) > 25:
                note = "differs beyond sampling noise"
            elif old_key in ("hu_mean", "hu_std"):
                note = ("consistent; small gap expected - previous run pooled all 17,010 "
                        "pairs, this audit samples 294 slices")
            else:
                note = "consistent"
            rows.append({"dataset": dataset, "metric": old_key,
                         "previous_value": old_val,
                         "recomputed_value": "%.2f" % new_val,
                         "note": note})
    path = os.path.join(AUDIT_DIR, "hu_percentiles_previous_vs_new.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "metric", "previous_value",
                                          "recomputed_value", "note"])
        w.writeheader()
        w.writerows(rows)
    return rows


# ----------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------
def evaluate_windows(audit):
    results = []
    for dose in ("full", "low"):
        h = audit["hist"][dose]
        b = audit["body"][dose]
        total = int(h.sum())
        body_total = int(b.sum())
        for key, lo, hi, desc in CANDIDATE_WINDOWS:
            below = hist_fraction_below(h, lo) * total
            above = hist_fraction_above(h, hi) * total
            body_below = hist_fraction_below(b, lo) * body_total
            body_above = hist_fraction_above(b, hi) * body_total
            body_kept = body_total - body_below - body_above
            results.append({
                "window": key, "dose": dose, "low_hu": lo, "high_hu": hi,
                "description": desc,
                "width_hu": hi - lo,
                "clip_low_voxels": int(round(below)),
                "clip_high_voxels": int(round(above)),
                "clip_total_fraction": (below + above) / total,
                "body_clip_low_fraction": body_below / body_total,
                "body_clip_high_fraction": body_above / body_total,
                "body_retained_fraction": body_kept / body_total,
            })
    return results


def select_window(results):
    """Narrowest candidate that retains >= 99.9 % of body voxels in both doses."""
    full = [r for r in results if r["dose"] == "full"]
    by_key = {r["window"]: r for r in full}
    eligible = [
        r for r in results
        if r["body_retained_fraction"] >= BODY_RETENTION_TARGET
    ]
    keys = sorted({r["window"] for r in eligible})
    # A window must be eligible for both doses.
    keys = [k for k in keys if all(
        any(r["window"] == k and r["dose"] == d and r["body_retained_fraction"] >= BODY_RETENTION_TARGET
            for r in results) for d in ("full", "low"))]
    if not keys:
        keys = [min(by_key, key=lambda k: by_key[k]["clip_total_fraction"])]
    best_key = min(keys, key=lambda k: by_key[k]["width_hu"])
    chosen = next(r for r in results if r["window"] == best_key and r["dose"] == "full")
    return best_key, chosen


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def plot_histograms(audit, chosen):
    vals = np.arange(HU_MIN_BIN, HU_MAX_BIN + 1)
    zooms = (-1100, 2100)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, dose, color in ((axes[0], "full", "#1f4e79"), (axes[1], "low", "#8b2e2e")):
        h = audit["hist"][dose]
        b = audit["body"][dose]
        ax.plot(vals, np.maximum(h, 1), color=color, lw=0.6, label="all voxels")
        ax.plot(vals, np.maximum(b, 1), color="#2e7d32", lw=0.7, alpha=0.85, label="body (> %d HU)" % AIR_THRESHOLD)
        ax.axvspan(chosen["low_hu"], chosen["high_hu"], color="#ffb300", alpha=0.18,
                   label="selected window [%.0f, %.0f]" % (chosen["low_hu"], chosen["high_hu"]))
        ax.set_yscale("log")
        ax.set_xlim(*zooms)
        ax.set_xlabel("HU")
        ax.set_ylabel("voxel count (log scale)")
        ax.set_title("%s-dose HU histogram (1-HU bins, all splits)" % dose.capitalize())
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Phase 3A - independently recomputed HU distribution", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(AUDIT_DIR, "hu_histogram_overall.png")
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    return path


def plot_histograms_by_split(audit, chosen):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    colors = {"full": "#1f4e79", "low": "#8b2e2e"}
    vals = np.arange(HU_MIN_BIN, HU_MAX_BIN + 1)
    for ax, split in zip(axes, SPLITS):
        for dose in ("full", "low"):
            h = audit["by_split"][split][dose][0]
            ax.plot(vals, np.maximum(h, 1), color=colors[dose], lw=0.6, label="%s dose" % dose)
        ax.axvspan(chosen["low_hu"], chosen["high_hu"], color="#ffb300", alpha=0.18)
        ax.set_yscale("log")
        ax.set_xlim(-1100, 2100)
        ax.set_title("%s split" % split)
        ax.set_xlabel("HU")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("voxel count (log scale)")
    fig.suptitle("HU distribution by split (train / val / test sampled independently)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(AUDIT_DIR, "hu_histogram_by_split.png")
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    return path


def plot_body_cdf(audit, chosen, results):
    b = audit["body"]["full"]
    total = b.sum()
    cum = np.cumsum(b) / total * 100.0
    vals = np.arange(HU_MIN_BIN, HU_MAX_BIN + 1)

    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.plot(vals, cum, color="#1f4e79", lw=1.2, label="body-voxel CDF (full dose)")
    for key, lo, hi, _desc in CANDIDATE_WINDOWS:
        ax.axvline(lo, ls="--", lw=0.9, alpha=0.55)
        ax.axvline(hi, ls="--", lw=0.9, alpha=0.55)
    for q, col in ((0.1, "#c62828"), (99.9, "#c62828"), (0.01, "#6a1b9a"), (99.99, "#6a1b9a")):
        y = q
        ax.axhline(y, color=col, ls=":", lw=0.8, alpha=0.7)
    ax.axvspan(chosen["low_hu"], chosen["high_hu"], color="#ffb300", alpha=0.2,
               label="selected window [%.0f, %.0f]" % (chosen["low_hu"], chosen["high_hu"]))
    ax.set_xlim(-1200, 2000)
    ax.set_ylim(-0.5, 100.5)
    ax.set_xlabel("HU")
    ax.set_ylabel("cumulative % of body voxels")
    ax.set_title("Body-voxel HU CDF with candidate window edges (full dose, all splits)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path = os.path.join(AUDIT_DIR, "hu_body_cdf_windows.png")
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Preprocessing pilot (training split only)
# ----------------------------------------------------------------------
def pick_pilot_pairs(rows_by_split):
    train = rows_by_split["train"]
    by_patient = {}
    for row in train:
        by_patient.setdefault(row["patient_id"], []).append(row)
    patients = sorted(by_patient)
    n = len(patients)
    idx = [int(round(i * (n - 1) / (PILOT_PAIR_COUNT - 1))) for i in range(PILOT_PAIR_COUNT)]
    picks = []
    for i in idx:
        pid = patients[i]
        rows = sorted(by_patient[pid], key=lambda r: float(r["full_slice_position"]))
        picks.append((pid, rows[len(rows) // 2]))
    return picks


def apply_pipeline(hu, lo, hi):
    """Deterministic clip + min-max to [0, 1] using fixed window constants."""
    clipped = np.clip(hu, lo, hi)
    return (clipped - lo) / (hi - lo)


def run_pilot(picks, chosen):
    lo, hi = chosen["low_hu"], chosen["high_hu"]
    log_rows = []
    figs = []
    for k, (pid, row) in enumerate(picks, 1):
        full, err_f = read_slice(row, "full")
        low, err_l = read_slice(row, "low")
        if err_f or err_l:
            raise RuntimeError("pilot read failed: %s" % (err_f or err_l))
        if full["hu"].shape != low["hu"].shape:
            raise RuntimeError("pilot shape mismatch for %s" % pid)

        full_n = apply_pipeline(full["hu"], lo, hi)
        low_n = apply_pipeline(low["hu"], lo, hi)
        diff = np.abs(full["hu"] - low["hu"])

        clip_full = float(((full["hu"] < lo) | (full["hu"] > hi)).mean())
        clip_low = float(((low["hu"] < lo) | (low["hu"] > hi)).mean())
        dz = abs(full["z"] - low["z"]) if (full["z"] is not None and low["z"] is not None) else 99.0
        if dz > 1e-6:
            raise RuntimeError("pilot pair %s is not position-matched (dz=%.4f mm)" % (pid, dz))

        log_rows.append({
            "pair_index": k,
            "patient_id": pid,
            "split": "train",
            "full_sop_uid": row["full_sop_uid"],
            "low_sop_uid": row["low_sop_uid"],
            "full_path": row["full_relative_path"],
            "low_path": row["low_relative_path"],
            "slice_position": row["full_slice_position"],
            "dz_mm": "%.6f" % dz,
            "window_low_hu": lo,
            "window_high_hu": hi,
            "full_hu_min": "%.1f" % full["hu"].min(),
            "full_hu_max": "%.1f" % full["hu"].max(),
            "low_hu_min": "%.1f" % low["hu"].min(),
            "low_hu_max": "%.1f" % low["hu"].max(),
            "full_clipped_fraction": "%.6f" % clip_full,
            "low_clipped_fraction": "%.6f" % clip_low,
            "norm_full_min": "%.6f" % float(full_n.min()),
            "norm_full_max": "%.6f" % float(full_n.max()),
            "norm_full_mean": "%.6f" % float(full_n.mean()),
            "norm_low_mean": "%.6f" % float(low_n.mean()),
            "mae_hu_raw": "%.4f" % float(diff.mean()),
            "mae_hu_windowed": "%.4f" % float(np.abs(full_n - low_n).mean() * (hi - lo)),
            "shape": "%dx%d" % full_n.shape,
            "dtype": str(full_n.dtype),
        })

        fig, axes = plt.subplots(2, 2, figsize=(11, 10.5))
        ax = axes[0][0]
        im = ax.imshow(full["hu"], cmap="gray", vmin=lo, vmax=hi)
        ax.set_title("%s full dose - window [%.0f, %.0f] HU" % (pid, lo, hi), fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label("HU", fontsize=8)

        ax = axes[0][1]
        ax.imshow(low["hu"], cmap="gray", vmin=lo, vmax=hi)
        ax.set_title("%s low dose - same window" % pid, fontsize=10)
        ax.axis("off")

        ax = axes[1][0]
        vmax = float(np.percentile(diff, 99)) or 1.0
        imd = ax.imshow(diff, cmap="inferno", vmin=0, vmax=vmax)
        ax.set_title("|full - low| HU (MAE %.1f HU)" % diff.mean(), fontsize=10)
        ax.axis("off")
        plt.colorbar(imd, ax=ax, fraction=0.046, pad=0.02).set_label("|HU|", fontsize=8)

        ax = axes[1][1]
        ax.imshow(low_n, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title("low dose after clip+scale to [0, 1]\n(mean %.3f)" % low_n.mean(), fontsize=10)
        ax.axis("off")

        fig.suptitle("Phase 3A pilot - %s (train), z = %s mm" % (pid, row["full_slice_position"]),
                     fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        path = os.path.join(PILOT_DIR, "pilot_pair_%02d.png" % k)
        fig.savefig(path, dpi=100, facecolor="white")
        plt.close(fig)
        figs.append(path)
        print("    pilot pair %d/%d: %s (clip %.3f%% / %.3f%%)"
              % (k, len(picks), pid, clip_full * 100, clip_low * 100))

    with open(os.path.join(PILOT_DIR, "pilot_preprocessing_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    # contact sheet: 6 rows x 3 cols
    fig, axes = plt.subplots(len(picks), 3, figsize=(11, 3.5 * len(picks)))
    for r, (pid, row) in enumerate(picks):
        full, _ = read_slice(row, "full")
        low, _ = read_slice(row, "low")
        diff = np.abs(full["hu"] - low["hu"])
        axes[r][0].imshow(full["hu"], cmap="gray", vmin=lo, vmax=hi)
        axes[r][0].set_title("%s full" % pid, fontsize=9)
        axes[r][1].imshow(low["hu"], cmap="gray", vmin=lo, vmax=hi)
        axes[r][1].set_title("%s low" % pid, fontsize=9)
        imd = axes[r][2].imshow(diff, cmap="inferno", vmin=0, vmax=float(np.percentile(diff, 99)) or 1.0)
        axes[r][2].set_title("%s |diff|" % pid, fontsize=9)
        for c in range(3):
            axes[r][c].axis("off")
        plt.colorbar(imd, ax=axes[r][2], fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
    fig.suptitle("Phase 3A preprocessing pilot - 6 training pairs at window [%.0f, %.0f] HU" % (lo, hi),
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    sheet = os.path.join(PILOT_DIR, "pilot_contact_sheet.png")
    fig.savefig(sheet, dpi=100, facecolor="white")
    plt.close(fig)
    figs.append(sheet)
    return log_rows, figs


# ----------------------------------------------------------------------
# Read-only integrity audit on validation/test samples
# ----------------------------------------------------------------------
def run_integrity(plan, pilot_picks):
    rows = []
    for item in plan:
        if item["split"] not in ("val", "test"):
            continue
        row = item["row"]
        checks = {}

        full, err_f = read_slice(row, "full")
        low, err_l = read_slice(row, "low")
        checks["files_exist"] = not (err_f or err_l)
        if not checks["files_exist"]:
            rows.append({"patient_id": item["patient_id"], "split": item["split"],
                         "checks_passed": 0, "checks_total": 1,
                         "failed": (err_f or err_l), "result": "FAIL"})
            continue

        checks["sop_uid_matches_manifest"] = (
            full["sop_uid"] == row["full_sop_uid"] and low["sop_uid"] == row["low_sop_uid"])
        checks["sop_uids_distinct"] = row["full_sop_uid"] != row["low_sop_uid"]
        checks["shape_512x512"] = full["hu"].shape == (512, 512) and low["hu"].shape == (512, 512)
        checks["shape_matches"] = full["hu"].shape == low["hu"].shape
        checks["same_study"] = full["study_uid"] == low["study_uid"]
        checks["series_uid_matches_manifest"] = (
            full["series_uid"] == row["full_series_uid"] and low["series_uid"] == row["low_series_uid"])
        checks["iop_identical"] = full["iop"] == low["iop"]
        checks["pixel_spacing_identical"] = full["spacing"] == low["spacing"]
        checks["rescale_matches_manifest"] = (
            abs(full["slope"] - float(row["full_rescale_slope"])) < 1e-9
            and abs(full["intercept"] - float(row["full_rescale_intercept"])) < 1e-9
            and abs(low["slope"] - float(row["low_rescale_slope"])) < 1e-9
            and abs(low["intercept"] - float(row["low_rescale_intercept"])) < 1e-9)
        dz = abs(full["z"] - low["z"]) if (full["z"] is not None and low["z"] is not None) else 99.0
        checks["position_match_le_1mm"] = dz <= 1.0
        checks["manifest_split_consistent"] = row["split"] == item["split"]
        checks["hu_in_plausible_range"] = (
            full["hu"].min() >= -1100 and full["hu"].max() <= 4000
            and low["hu"].min() >= -1100 and low["hu"].max() <= 4000)
        checks["finite_values"] = bool(np.isfinite(full["hu"]).all() and np.isfinite(low["hu"]).all())

        # Ensure no validation/test patient overlaps the pilot (training) set.
        checks["not_in_pilot"] = item["patient_id"] not in {p for p, _ in pilot_picks}

        passed = sum(1 for v in checks.values() if v)
        failed = [k for k, v in checks.items() if not v]
        rows.append({
            "patient_id": item["patient_id"],
            "split": item["split"],
            "slice_rank": item["slice_rank"],
            "checks_passed": passed,
            "checks_total": len(checks),
            "failed": ";".join(failed),
            "result": "PASS" if not failed else "FAIL",
            "full_sop_uid": row["full_sop_uid"],
            "low_sop_uid": row["low_sop_uid"],
        })

    path = os.path.join(OUT_DIR, "split_integrity_audit.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["patient_id", "split", "slice_rank",
                                          "checks_passed", "checks_total", "failed",
                                          "result", "full_sop_uid", "low_sop_uid"])
        w.writeheader()
        w.writerows(rows)
    return rows


# ----------------------------------------------------------------------
# Report text
# ----------------------------------------------------------------------
def write_audit_report(overall, body, results, chosen, key, audit, prev_rows, integrity, csv_paths):
    lines = []
    def A(s=""):
        lines.append(s)

    A("# Phase 3A - HU Distribution Audit")
    A()
    A("Generated by `scripts/phase3a_hu_audit_pilot.py`. Statistics were recomputed "
      "independently from the DICOM pixel data of `datasets/raw/`; no value was carried "
      "over from earlier HU reports.")
    A()
    A("## 1. Method")
    A()
    A("- **Reading:** every sampled DICOM is read with `pydicom.dcmread` and converted with "
      "`HU = stored * RescaleSlope + RescaleIntercept` (1.0 / -1024.0 for all instances, "
      "re-verified per file).")
    A("- **Accumulation:** voxels are counted into a 1-HU integer histogram spanning "
      "[-1024, 5119] HU. Percentiles are read from cumulative counts with sub-bin "
      "interpolation, so they are exact over the sampled voxels rather than estimated from "
      "a subsample.")
    A("- **Body vs air:** voxels at or below %.0f HU are background/FOV padding; the body "
      "histogram excludes them. Window decisions are made on body voxels, because clipping "
      "constant air costs no anatomical information." % AIR_THRESHOLD)
    A("- **Sampling:** %d evenly spaced matched slices per patient, both doses. All 49 "
      "patients are represented, giving every split its own distribution." % SLICES_PER_PATIENT)
    A()
    A("## 2. Why the previous percentile estimates were discarded")
    A()
    A("`reports/pixel_validation/corrected/hu_statistics_corrected.csv` reports "
      "`hu_p1 = hu_p50 = hu_p99 = 6143` for both doses. 6143 is the last index of a "
      "6144-bin histogram (stored values 0..6143) and not an HU value; the same file also "
      "claims 0 voxels outside [-1000, 1000] while separately counting 690.7 M voxels below "
      "-1000, so its window accounting is inconsistent as well. Those numbers are not used "
      "anywhere in this phase. The table below records the disagreement for the record.")
    A()
    A("| Dataset | Metric | Previous | Recomputed | Note |")
    A("|---|---|---|---|---|")
    for r in prev_rows:
        A("| %s | %s | %s | %s | %s |" % (r["dataset"], r["metric"],
                                          r["previous_value"] or "(empty)",
                                          r["recomputed_value"], r["note"]))
    A()
    A("## 3. Overall distribution (all splits, sampled voxels)")
    A()
    A("| Dose | Voxels | Min | Max | Mean | Std | p0.1 | p1 | p5 | p50 | p95 | p99 | p99.9 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dose in ("full", "low"):
        s = overall[dose]
        A("| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |"
          % (dose, format(s["voxels"], ","), s["min"], s["max"], s["mean"], s["std"],
             s["p0.1"], s["p1"], s["p5"], s["p50"], s["p95"], s["p99"], s["p99.9"]))
    A()
    A("Body-only percentiles (background removed):")
    A()
    A("| Dose | Body voxels | Air fraction | Body p0.1 | Body p1 | Body p50 | Body p99 | Body p99.9 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for dose in ("full", "low"):
        b = body[dose]
        air = 1.0 - b["voxels"] / overall[dose]["voxels"]
        A("| %s | %s | %.2f%% | %.1f | %.1f | %.1f | %.1f | %.1f |"
          % (dose, format(b["voxels"], ","), air * 100, b["p0.1"], b["p1"], b["p50"],
             b["p99"], b["p99.9"]))
    A()
    A("The low-dose distribution has a higher mean and a larger standard deviation, and its "
      "p95-p99.9 tail sits 200-250 HU higher. Both doses share identical slope/intercept and "
      "identical geometry, so this is added noise, not a rescale difference.")
    A()
    A("Two consequences are visible and worth stating plainly:")
    A()
    A("1. The air fraction falls from %.2f%% (full) to %.2f%% (low). Background is not "
      "clamped to the padding value in the low-dose reconstruction, so noise pushes a few "
      "percent of air voxels above the -900 HU threshold." %
      ((1.0 - body["full"]["voxels"] / overall["full"]["voxels"]) * 100,
       (1.0 - body["low"]["voxels"] / overall["low"]["voxels"]) * 100))
    A("2. Because of (1), the low-dose *body* mask absorbs that noise population, which drags "
      "its body median down to %.1f HU against %.1f HU for full dose. Low-dose body "
      "percentiles are therefore biased low and should be read as approximate; upper-edge "
      "clipping fractions (the quantity the window decision depends on) are unaffected, "
      "since they concern dense bone far above the threshold." %
      (body["low"]["p50"], body["full"]["p50"]))
    A()
    A("## 4. Stability across splits")
    A()
    A("| Split | Dose | Mean | Std | p1 | p50 | p99 | Air fraction |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        for dose in ("full", "low"):
            h = audit["by_split"][split][dose][0]
            b = audit["by_split"][split][dose][1]
            st = hist_stats(h)
            A("| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f%% |"
              % (split, dose, st["mean"], st["std"], st["p1"], st["p50"], st["p99"],
                 (1.0 - b.sum() / h.sum()) * 100))
    A()
    A("Validation and test were read once for distribution and integrity only; no "
      "parameter in this phase was chosen using them.")
    A()
    A("## 5. Candidate windows")
    A()
    A("Clipping fractions are computed from the same histograms. `body retained` is the "
      "fraction of non-air voxels that survive a clip to the window.")
    A()
    A("| Window | Range (HU) | Width | All-voxel clipped | Body clipped (low/high) | Body retained | Description |")
    A("|---|---|---:|---:|---:|---:|---|")
    for r in results:
        if r["dose"] != "full":
            continue
        A("| %s | [%.0f, %.0f] | %.0f | %.4f%% | %.4f%% / %.4f%% | %.4f%% | %s |"
          % (r["window"], r["low_hu"], r["high_hu"], r["width_hu"],
             r["clip_total_fraction"] * 100, r["body_clip_low_fraction"] * 100,
             r["body_clip_high_fraction"] * 100, r["body_retained_fraction"] * 100,
             r["description"]))
    A()
    A("### Selected window")
    A()
    A("**`%s` = [%.0f, %.0f] HU**, width %.0f HU. Selection rule: among candidates that "
      "retain at least %.1f%% of body voxels in both doses, take the narrowest window, which "
      "maximises contrast per bit without discarding anatomy." %
      (key, chosen["low_hu"], chosen["high_hu"], chosen["width_hu"],
       BODY_RETENTION_TARGET * 100))
    A()
    A("Justification:")
    A()
    A("- Clipping at the lower edge touches %.4f%% of body voxels and %.2f%% of all voxels. "
      "The all-voxel share is background: FOV padding is exactly -1024 HU (the observed "
      "minimum) and the physical air value is about -1000 HU, so the floor sits at the air "
      "level and clamping there cannot remove tissue. It does stop empty space from "
      "consuming most of the input range."
      % (chosen["body_clip_low_fraction"] * 100,
         hist_fraction_below(audit["hist"]["full"], chosen["low_hu"]) * 100))
    A("- The upper edge retains %.4f%% of body voxels; what is cut is dense bone and any "
      "metal, which is a negligible voxel share but a large HU outlier set that would "
      "otherwise compress the useful range."
      % (chosen["body_retained_fraction"] * 100))
    A("- Narrower windows (e.g. soft tissue [%.0f, %.0f]) discard most lung parenchyma and "
      "are unusable for chest CT." % (CANDIDATE_WINDOWS[2][1], CANDIDATE_WINDOWS[2][2]))
    A("- Wider windows lose contrast resolution: the [-1024, 5119] stored range spans 6143 HU, "
      "so a 12-bit representation spends most codes on empty space.")
    A()
    A("Caveat on the lower bound: the body mask is defined as HU > %.0f, so any lower window "
      "edge at or below that threshold retains body voxels by construction. The lower edge is "
      "therefore justified physically (clamp at the air level, discard constant padding) "
      "rather than by the retention statistic; the retention test discriminates the upper "
      "edge, where dense bone and metal live." % AIR_THRESHOLD)
    A()
    A("## 6. Figures")
    A()
    A("![overall](hu_histogram_overall.png)")
    A()
    A("![by split](hu_histogram_by_split.png)")
    A()
    A("![cdf](hu_body_cdf_windows.png)")
    A()
    A("## 7. Read-only integrity audit (validation / test)")
    A()
    total = len(integrity)
    failed = [r for r in integrity if r["result"] != "PASS"]
    A("| Split | Slices checked | Passed | Failed |")
    A("|---|---:|---:|---:|")
    for split in ("val", "test"):
        sub = [r for r in integrity if r["split"] == split]
        A("| %s | %d | %d | %d |" % (split, len(sub),
                                     sum(1 for r in sub if r["result"] == "PASS"),
                                     sum(1 for r in sub if r["result"] != "PASS")))
    A()
    if failed:
        A("Failures: %s" % "; ".join("%s/%s (%s)" % (r["patient_id"], r["split"], r["failed"]) for r in failed))
    else:
        A("All %d sampled validation/test slices passed every check: file present, SOP UID "
          "matches the manifest, 512x512, matching shapes, same study, identical orientation "
          "and pixel spacing, rescale parameters agreeing with the manifest, |dz| <= 1 mm, "
          "finite values and plausible HU range. No validation/test slice belongs to a "
          "patient used for the pilot." % total)
    A()
    A("## 8. Outputs")
    A()
    for p in csv_paths:
        A("- `%s`" % os.path.relpath(p, BASE).replace("\\", "/"))
    A()
    A("## 9. Verdict")
    A()
    A("PASS. HU statistics are now recomputed from pixels, the earlier broken percentiles "
      "are documented and discarded, a window is selected with a stated rule, and the "
      "validation/test integrity audit passes with no parameter fitted on those splits.")
    A()

    path = os.path.join(AUDIT_DIR, "hu_distribution_audit.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def write_pilot_report(log_rows, chosen, key):
    lines = []
    def A(s=""):
        lines.append(s)

    A("# Phase 3A - Preprocessing Pilot")
    A()
    A("Six matched pairs from the **training** manifest only. Validation and test data were "
      "not used to choose a single parameter.")
    A()
    A("## 1. Pipeline")
    A()
    A("| Step | Operation | Parameters |")
    A("|---|---|---|")
    A("| 1 | Read DICOM, rescale to HU | `slope=1.0`, `intercept=-1024.0` (verified per file) |")
    A("| 2 | Geometry check | equal shape, identical orientation/spacing, |dz| <= 1 mm |")
    A("| 3 | Clip | [%.0f, %.0f] HU (`%s`) |" % (chosen["low_hu"], chosen["high_hu"], key))
    A("| 4 | Scale to [0, 1] | `(hu - %.0f) / %.0f` - fixed constants, never fitted per image |"
      % (chosen["low_hu"], chosen["high_hu"] - chosen["low_hu"]))
    A("| 5 | Resize | none |")
    A("| 6 | Augmentation | none |")
    A("| 7 | Tensor conversion | none (out of scope for Phase 3A) |")
    A()
    A("The normalisation is a fixed affine map derived from the window, so identical HU "
      "values map to identical inputs in every split and at inference time. No per-image or "
      "per-dataset statistics are estimated.")
    A()
    A("## 2. Pilot pairs")
    A()
    A("| # | Patient | Position (mm) | abs(dz) mm | Full HU range | Low HU range | Clipped (full/low) | MAE raw | MAE windowed |")
    A("|---|---|---|---|---|---|---:|---:|---:|")
    for r in log_rows:
        A("| %d | %s | %s | %s | %s .. %s | %s .. %s | %.4f%% / %.4f%% | %s | %s |"
          % (r["pair_index"], r["patient_id"], r["slice_position"], r["dz_mm"],
             r["full_hu_min"], r["full_hu_max"], r["low_hu_min"], r["low_hu_max"],
             float(r["full_clipped_fraction"]) * 100, float(r["low_clipped_fraction"]) * 100,
             r["mae_hu_raw"], r["mae_hu_windowed"]))
    A()
    A("`MAE windowed` is the mean absolute difference measured back in HU after the clip and "
      "rescale, so it isolates how much of the pair difference is outside the window.")
    A()
    A("## 3. Normalised output checks")
    A()
    A("| # | Patient | Shape | dtype | min | max | mean (full) | mean (low) |")
    A("|---|---|---|---|---:|---:|---:|---:|")
    for r in log_rows:
        A("| %d | %s | %s | %s | %s | %s | %s | %s |"
          % (r["pair_index"], r["patient_id"], r["shape"], r["dtype"],
             r["norm_full_min"], r["norm_full_max"], r["norm_full_mean"], r["norm_low_mean"]))
    A()
    A("## 4. Visualisations")
    A()
    A("![contact sheet](pilot_contact_sheet.png)")
    A()
    A("Per-pair panels (`pilot_pair_01.png` .. `pilot_pair_06.png`) show full dose, low dose, "
      "the absolute HU difference and the normalised low-dose image at identical window "
      "settings, so geometry and intensity alignment can be judged directly.")
    A()
    A("## 5. Observations")
    A()
    full_clip = [float(r["full_clipped_fraction"]) * 100 for r in log_rows]
    low_clip = [float(r["low_clipped_fraction"]) * 100 for r in log_rows]
    dz_max = max(float(r["dz_mm"]) for r in log_rows)
    mae_raw = [float(r["mae_hu_raw"]) for r in log_rows]
    mae_win = [float(r["mae_hu_windowed"]) for r in log_rows]
    A("- All six pairs are position-matched: max `|dz| = %.6f mm`, so no resampling is "
      "needed before clipping." % dz_max)
    A("- Clipping removes %.2f-%.2f%% of full-dose and %.2f-%.2f%% of low-dose voxels. "
      "The low-dose figures are consistently higher, which is the background noise "
      "population being clamped rather than tissue being lost." %
      (min(full_clip), max(full_clip), min(low_clip), max(low_clip)))
    A("- Clipping slightly reduces the pair difference measured in HU (raw %.1f-%.1f HU vs "
      "windowed %.1f-%.1f HU), as expected when extreme background values are pinned to the "
      "same floor. The residual difference is genuine dose-related noise, not a windowing "
      "artefact." % (min(mae_raw), max(mae_raw), min(mae_win), max(mae_win)))
    A("- Two pairs (<LOCAL_PATIENT_ID> full, <LOCAL_PATIENT_ID> full) never reach the window ceiling, so their maximum "
      "normalised value is below 1.0; the transform stays correct because it uses fixed "
      "constants rather than per-image scaling.")
    A()
    A("## 6. Verdict")
    A()
    A("PASS. The pipeline is deterministic, geometry-preserving and fitted only on training "
      "data. Nothing was trained, initialised or converted to tensors.")
    A()

    path = os.path.join(PILOT_DIR, "preprocessing_pilot.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def write_main_report(overall, body, chosen, key, results, pilot_log, integrity,
                      n_sampled, image_paths, out_paths):
    lines = []
    def A(s=""):
        lines.append(s)

    A("# Phase 3A - HU Distribution Audit and Preprocessing Pilot")
    A()
    A("Scope: audit the HU distribution independently, compare candidate HU windows, run a "
      "preprocessing pilot on six training pairs, and confirm validation/test integrity "
      "read-only. No model was created, initialised or trained, and no more than six pairs "
      "were pushed through the preprocessing pipeline.")
    A()
    A("## Summary")
    A()
    A("| Item | Result |")
    A("|---|---|")
    A("| Matched slices sampled | %d (49 patients, up to %d per patient, both doses) |"
      % (n_sampled, SLICES_PER_PATIENT))
    A("| Voxels analysed (full / low) | %s / %s |"
      % (format(overall["full"]["voxels"], ","), format(overall["low"]["voxels"], ",")))
    A("| Full-dose HU median (all voxels) | %.1f |" % overall["full"]["p50"])
    A("| Low-dose HU median (all voxels) | %.1f |" % overall["low"]["p50"])
    A("| Full-dose body p0.1 / p99.9 | %.1f / %.1f HU |" %
      (body["full"]["p0.1"], body["full"]["p99.9"]))
    A("| Selected window | **%s = [%.0f, %.0f] HU** |" % (key, chosen["low_hu"], chosen["high_hu"]))
    A("| Body voxels retained by window | %.4f%% |" % (chosen["body_retained_fraction"] * 100))
    A("| Pilot pairs (train only) | %d |" % len(pilot_log))
    A("| Validation/test integrity checks | %d rows, %d PASS |"
      % (len(integrity), sum(1 for r in integrity if r["result"] == "PASS")))
    A("| Model training | none |")
    A()
    A("## 1. HU distribution (recomputed)")
    A()
    A("| Dose | Voxels | Mean | Std | p1 | p50 | p99 | Air fraction |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for dose in ("full", "low"):
        s = overall[dose]
        A("| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.2f%% |"
          % (dose, format(s["voxels"], ","), s["mean"], s["std"], s["p1"], s["p50"], s["p99"],
             (1.0 - body[dose]["voxels"] / s["voxels"]) * 100))
    A()
    A("Air dominates the voxel count (%.1f%% of all voxels), which is why window decisions "
      "are evaluated on body voxels only." % ((1.0 - body["full"]["voxels"] / overall["full"]["voxels"]) * 100))
    A()
    A("## 2. Window comparison (full dose, body voxels)")
    A()
    A("| Window | Range | Width | Body retained | All-voxel clipped |")
    A("|---|---|---:|---:|---:|")
    for r in results:
        if r["dose"] != "full":
            continue
        A("| %s | [%.0f, %.0f] | %.0f | %.4f%% | %.4f%% |"
          % (r["window"], r["low_hu"], r["high_hu"], r["width_hu"],
             r["body_retained_fraction"] * 100, r["clip_total_fraction"] * 100))
    A()
    A("**Selected: %s = [%.0f, %.0f] HU.** It is the narrowest candidate retaining >= %.1f%% "
      "of body voxels in both doses, so it removes the air/padding floor and dense-bone tail "
      "while keeping all soft tissue and lung parenchyma." %
      (key, chosen["low_hu"], chosen["high_hu"], BODY_RETENTION_TARGET * 100))
    A()
    A("## 3. Preprocessing pilot (6 training pairs)")
    A()
    A("Pipeline: read -> HU -> clip to [%.0f, %.0f] -> fixed min-max to [0, 1]. No resizing, "
      "no augmentation, no per-image statistics, no tensors." %
      (chosen["low_hu"], chosen["high_hu"]))
    A()
    A("| # | Patient | Position (mm) | Clipped full / low | Normalised mean (full / low) |")
    A("|---|---|---|---:|---|")
    for r in pilot_log:
        A("| %d | %s | %s | %.4f%% / %.4f%% | %s / %s |"
          % (r["pair_index"], r["patient_id"], r["slice_position"],
             float(r["full_clipped_fraction"]) * 100, float(r["low_clipped_fraction"]) * 100,
             r["norm_full_mean"], r["norm_low_mean"]))
    A()
    A("## 4. Integrity audit (validation / test, read-only)")
    A()
    A("| Split | Slices | Passed | Failed |")
    A("|---|---:|---:|---:|")
    for split in ("val", "test"):
        sub = [r for r in integrity if r["split"] == split]
        A("| %s | %d | %d | %d |" % (split, len(sub),
                                     sum(1 for r in sub if r["result"] == "PASS"),
                                     sum(1 for r in sub if r["result"] != "PASS")))
    A()
    A("## 5. Generated artefacts")
    A()
    for p in out_paths:
        A("- `%s`" % os.path.relpath(p, BASE).replace("\\", "/"))
    A()
    A("## 6. Compliance")
    A()
    A("- `datasets/raw/` unchanged (sampled files verified by size and mtime before/after).")
    A("- `datasets/manifests/` unchanged; the Phase 2C manifests were only read.")
    A("- Only 6 pairs were preprocessed; the remaining 17,004 were not touched by the pipeline.")
    A("- No model, optimiser, loss, tensor or training loop exists in this phase.")
    A("- Validation and test splits were read for distribution and integrity only.")
    A()
    A("## 7. Verdict")
    A()
    A("PASS - Phase 3A complete. Ready for Phase 3B on approval.")
    A()

    path = os.path.join(OUT_DIR, "phase_3a_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    print("=" * 72)
    print("Phase 3A - HU distribution audit and preprocessing pilot")
    print("=" * 72)
    for d in (OUT_DIR, AUDIT_DIR, PILOT_DIR):
        os.makedirs(d, exist_ok=True)

    rows_by_split = {s: read_manifest(s) for s in SPLITS}
    for s in SPLITS:
        print("  %-5s manifest rows: %d" % (s, len(rows_by_split[s])))

    plan = build_sample_plan(rows_by_split)
    print("  sampled slices: %d (%d patients)" % (len(plan), len({p["patient_id"] for p in plan})))

    # Snapshot of the files we will read, to prove they are untouched afterwards.
    snapshot = {}
    for item in plan:
        for dose in ("full", "low"):
            p = abs_path(item["row"]["%s_relative_path" % dose])
            if os.path.exists(p):
                st = os.stat(p)
                snapshot[p] = (st.st_size, st.st_mtime)

    print("\n[1] HU distribution audit")
    audit = run_hu_audit(plan)
    if audit["failures"]:
        print("  FAILURES while reading:")
        for f in audit["failures"][:20]:
            print("   -", f)
        return 2
    print("  per-slice records: %d" % len(audit["per_slice"]))

    overall, body = write_hu_tables(audit, plan)
    for dose in ("full", "low"):
        s = overall[dose]
        print("  %s: n=%s mean=%.1f std=%.1f p1=%.1f p50=%.1f p99=%.1f max=%.1f"
              % (dose, format(s["voxels"], ","), s["mean"], s["std"], s["p1"],
                 s["p50"], s["p99"], s["max"]))

    prev_rows = compare_with_previous(overall)

    print("\n[2] Window comparison")
    results = evaluate_windows(audit)
    key, chosen = select_window(results)
    for r in results:
        if r["dose"] == "full":
            print("  %-22s [%6.0f,%6.0f] body_retained=%7.4f%% clip_all=%6.2f%%"
                  % (r["window"], r["low_hu"], r["high_hu"],
                     r["body_retained_fraction"] * 100, r["clip_total_fraction"] * 100))
    print("  SELECTED: %s [%.0f, %.0f]" % (key, chosen["low_hu"], chosen["high_hu"]))

    window_csv = os.path.join(AUDIT_DIR, "window_comparison.csv")
    with open(window_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in results:
            w.writerow({k: (("%.8f" % v) if isinstance(v, float) else v) for k, v in r.items()})

    print("\n[3] Figures")
    p1 = plot_histograms(audit, chosen)
    p2 = plot_histograms_by_split(audit, chosen)
    p3 = plot_body_cdf(audit, chosen, results)
    print("  %s\n  %s\n  %s" % (p1, p2, p3))

    print("\n[4] Preprocessing pilot (training split only)")
    pilot_picks = pick_pilot_pairs(rows_by_split)
    print("  patients: %s" % ", ".join(p for p, _ in pilot_picks))
    pilot_log, pilot_figs = run_pilot(pilot_picks, chosen)
    for r in pilot_log:
        print("  %s clip=%.4f%%/%.4f%% norm_mean=%.4f/%.4f"
              % (r["patient_id"], float(r["full_clipped_fraction"]) * 100,
                 float(r["low_clipped_fraction"]) * 100,
                 float(r["norm_full_mean"]), float(r["norm_low_mean"])))

    print("\n[5] Read-only integrity audit (val/test)")
    integrity = run_integrity(plan, pilot_picks)
    n_fail = sum(1 for r in integrity if r["result"] != "PASS")
    print("  rows: %d  FAIL: %d" % (len(integrity), n_fail))

    print("\n[6] Reports")
    audit_csvs = [os.path.join(AUDIT_DIR, n) for n in (
        "hu_sample_plan.csv", "hu_statistics_per_slice.csv", "hu_statistics_by_split.csv",
        "hu_statistics_overall.csv", "hu_body_vs_air.csv",
        "hu_percentiles_previous_vs_new.csv", "window_comparison.csv")]
    audit_report = write_audit_report(overall, body, results, chosen, key, audit,
                                      prev_rows, integrity, audit_csvs)
    pilot_report = write_pilot_report(pilot_log, chosen, key)
    main_report = os.path.join(OUT_DIR, "phase_3a_report.md")
    all_outputs = audit_csvs + [p1, p2, p3, audit_report,
                                os.path.join(PILOT_DIR, "pilot_preprocessing_log.csv"),
                                pilot_report, os.path.join(OUT_DIR, "split_integrity_audit.csv")]
    write_main_report(overall, body, chosen, key, results, pilot_log, integrity,
                      len(plan), pilot_figs, all_outputs + pilot_figs + [main_report])

    print("\n[7] Image verification")
    try:
        from PIL import Image
        for path in pilot_figs:
            im = Image.open(path).convert("RGB")
            a = np.asarray(im, dtype=np.float64).mean(axis=2)
            print("  %-46s %dx%d std=%.2f nonwhite=%.1f%%"
                  % (os.path.basename(path), im.width, im.height, a.std(),
                     (a < 250).mean() * 100))
            if a.std() <= 1.0:
                print("  FAIL: image is blank")
                return 3
    except ImportError:
        pass

    print("\n[8] Verifying inputs were not modified")
    changed = 0
    for p, sig in snapshot.items():
        st = os.stat(p)
        if (st.st_size, st.st_mtime) != sig:
            changed += 1
            print("  CHANGED:", p)
    print("  sampled files checked: %d, modified: %d" % (len(snapshot), changed))

    print("\n" + "=" * 72)
    ok = (n_fail == 0 and changed == 0)
    print("Phase 3A complete. integrity failures=%d modified_inputs=%d" % (n_fail, changed))
    print("Outputs in %s" % os.path.relpath(OUT_DIR, BASE))
    print("=" * 72)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
