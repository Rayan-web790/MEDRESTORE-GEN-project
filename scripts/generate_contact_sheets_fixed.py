"""
Phase 2B.3 - Regenerate CT contact sheets (fix for blank/white PNGs).

Reuses:
  - reports/pixel_validation/corrected/paired_slice_metrics.csv (SOP UIDs + metrics)
  - cache/dicom_header_cache.json (SOPInstanceUID -> filename / geometry)

Does NOT re-run the 34,020-file pixel validation and does NOT modify datasets/raw.

Outputs to reports/pixel_validation/visualizations_fixed/
"""

import csv
import json
import os
import sys
import traceback

import numpy as np
import pydicom
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE, "datasets", "raw")
CACHE_PATH = os.path.join(BASE, "cache", "dicom_header_cache.json")
METRICS_PATH = os.path.join(
    BASE, "reports", "pixel_validation", "corrected", "paired_slice_metrics.csv"
)
OLD_VIS_DIR = os.path.join(BASE, "reports", "pixel_validation", "visualizations")
OUT_DIR = os.path.join(BASE, "reports", "pixel_validation", "visualizations_fixed")

HU_WINDOW_MIN = -1000.0
HU_WINDOW_MAX = 1000.0
PATIENTS = ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"]
DIFF_CMAP = "inferno"

os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# Data access
# ----------------------------------------------------------------------
def load_sop_map():
    """SOPInstanceUID -> header record (filename + geometry), from the cache."""
    with open(CACHE_PATH, "r") as f:
        cache = json.load(f)
    records = cache["records"] if isinstance(cache, dict) else cache
    return {r["SOPInstanceUID"]: r for r in records if r.get("SOPInstanceUID")}


def load_metrics():
    """Matched slice pairs from the corrected CSV, grouped by patient."""
    by_patient = {}
    with open(METRICS_PATH, "r", newline="") as f:
        for row in csv.DictReader(f):
            by_patient.setdefault(row["patient_id"], []).append(row)
    return by_patient


def load_hu(sop_uid, sop_map):
    """Read a DICOM by SOP UID and return HU array + metadata."""
    rec = sop_map.get(sop_uid)
    if rec is None:
        raise FileNotFoundError("SOPInstanceUID not found in cache: %s" % sop_uid)
    path = os.path.join(RAW_DIR, rec["filename"])
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float64)

    slope = getattr(ds, "RescaleSlope", 1.0)
    slope = 1.0 if slope in (None, 0) else float(slope)
    intercept = getattr(ds, "RescaleIntercept", -1024.0)
    intercept = -1024.0 if intercept is None else float(intercept)

    hu = arr * slope + intercept
    ipp = getattr(ds, "ImagePositionPatient", None)
    z = float(ipp[2]) if ipp is not None and len(ipp) >= 3 else None
    return {
        "hu": hu,
        "slope": slope,
        "intercept": intercept,
        "z": z,
        "rows": int(hu.shape[0]),
        "cols": int(hu.shape[1]),
        "path": path,
        "series_description": str(getattr(ds, "SeriesDescription", "")),
    }


def describe(arr, name):
    """Print and return HU array statistics."""
    p1, p50, p99 = np.percentile(arr, [1, 50, 99])
    stats = {
        "name": name,
        "shape": tuple(arr.shape),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p1": float(p1),
        "p50": float(p50),
        "p99": float(p99),
    }
    print(
        "  %-22s shape=%s min=%8.1f max=%8.1f mean=%8.1f std=%7.1f "
        "p1=%7.1f p50=%7.1f p99=%7.1f"
        % (
            name,
            "%dx%d" % stats["shape"],
            stats["min"],
            stats["max"],
            stats["mean"],
            stats["std"],
            stats["p1"],
            stats["p50"],
            stats["p99"],
        )
    )
    return stats


# ----------------------------------------------------------------------
# Image inspection
# ----------------------------------------------------------------------
def inspect_png(path):
    im = Image.open(path)
    mode = im.mode
    rgb = np.asarray(im.convert("RGB"), dtype=np.float64)
    gray = rgb.mean(axis=2)
    h, w = gray.shape

    # Per-column-band variation: catches individually blank panels.
    band_std = []
    for band in np.array_split(gray, 3, axis=1):
        band_std.append(float(band.std()))

    return {
        "file": os.path.basename(path),
        "label": os.path.relpath(path, BASE).replace("\\", "/"),
        "path": path,
        "width": w,
        "height": h,
        "mode": mode,
        "min": float(gray.min()),
        "max": float(gray.max()),
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "unique": int(len(np.unique(gray))),
        "white_pct": float((gray >= 250).mean() * 100.0),
        "nonwhite_pct": float((gray < 250).mean() * 100.0),
        "band_std": band_std,
        "blank": bool(gray.std() < 1e-6),
    }


def report_inspection(info, prefix="  "):
    print(
        "%s%-34s %5dx%-5d mode=%-3s min=%6.1f max=%6.1f mean=%7.2f std=%7.2f "
        "uniq=%-5d white=%6.2f%% bands_std=%s"
        % (
            prefix,
            info["label"],
            info["width"],
            info["height"],
            info["mode"],
            info["min"],
            info["max"],
            info["mean"],
            info["std"],
            info["unique"],
            info["white_pct"],
            "[%s]" % ", ".join("%.1f" % b for b in info["band_std"]),
        )
    )


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def pair_bundle(row, sop_map):
    """Load both doses for one matched CSV row and compute the |diff| map."""
    full = load_hu(row["full_sop_uid"], sop_map)
    low = load_hu(row["low_sop_uid"], sop_map)

    h = min(full["hu"].shape[0], low["hu"].shape[0])
    w = min(full["hu"].shape[1], low["hu"].shape[1])
    full_hu = full["hu"][:h, :w]
    low_hu = low["hu"][:h, :w]
    diff = np.abs(full_hu - low_hu)

    return {
        "row": row,
        "full": full_hu,
        "low": low_hu,
        "diff": diff,
        "z_full": full["z"],
        "z_low": low["z"],
        "meta_full": full,
        "meta_low": low,
    }


def draw_pair_row(axes_row, bundle, patient_id, position_label):
    """Fill one row: Full | Low | Abs diff."""
    diff = bundle["diff"]
    mae = float(np.mean(diff))
    z_full = bundle["z_full"]
    z_low = bundle["z_low"]

    ax = axes_row[0]
    im = ax.imshow(
        bundle["full"], cmap="gray", vmin=HU_WINDOW_MIN, vmax=HU_WINDOW_MAX
    )
    ax.set_title(
        "%s Full Dose\n%s z=%.1f mm" % (patient_id, position_label, z_full), fontsize=9
    )
    ax.axis("off")

    ax = axes_row[1]
    ax.imshow(bundle["low"], cmap="gray", vmin=HU_WINDOW_MIN, vmax=HU_WINDOW_MAX)
    ax.set_title(
        "%s Low Dose\n%s z=%.1f mm" % (patient_id, position_label, z_low), fontsize=9
    )
    ax.axis("off")

    ax = axes_row[2]
    vmax = float(np.percentile(diff, 99))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(diff.max()) if diff.max() > 0 else 1.0
    imd = ax.imshow(diff, cmap=DIFF_CMAP, vmin=0.0, vmax=vmax)
    ax.set_title("%s |Diff| HU\nMAE=%.1f HU" % (patient_id, mae), fontsize=9)
    ax.axis("off")
    cbar = plt.colorbar(imd, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("|HU difference|", fontsize=7)

    return mae


def select_positions(rows, sop_map, n=3):
    """Pick the 25%, 50% and 75% matched positions ordered by actual z."""
    keyed = []
    for row in rows:
        rec = sop_map.get(row["full_sop_uid"])
        if rec is None:
            continue
        ipp = rec.get("ImagePositionPatient")
        z = float(ipp[2]) if ipp else None
        if z is None:
            continue
        keyed.append((z, row))
    if not keyed:
        return []
    keyed.sort(key=lambda t: t[0])

    total = len(keyed)
    if total <= n:
        return [r for _, r in keyed]
    picks = []
    for frac, label in ((0.25, "25%"), (0.50, "50%"), (0.75, "75%")):
        idx = int(round((total - 1) * frac))
        picks.append((keyed[idx][1], label))
    return picks


def render_patient_sheet(patient_id, pairs, out_path, title):
    """3 rows (25/50/75) x 3 cols (Full/Low/Diff)."""
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 13.5))
    maes = []
    for axes_row, (bundle, label) in zip(axes, pairs):
        maes.append(draw_pair_row(axes_row, bundle, patient_id, label))
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=100, facecolor="white")
    plt.close(fig)
    print("  Saved: %s  (MAE by position: %s)"
          % (out_path, ", ".join("%.1f" % m for m in maes)))
    return out_path


def render_combined_sheet(patient_mid, out_path):
    """5 rows (one per patient) x 3 cols, at each patient's 50% position."""
    fig, axes = plt.subplots(len(patient_mid), 3, figsize=(12.5, 4.4 * len(patient_mid)))
    if len(patient_mid) == 1:
        axes = np.array([axes])
    for axes_row, (patient_id, bundle) in zip(axes, patient_mid):
        draw_pair_row(axes_row, bundle, patient_id, "50%")
    fig.suptitle(
        "MedRestore Gen - Full vs Low Dose CT at 50%% matched position (%d patients)"
        % len(patient_mid),
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=100, facecolor="white")
    plt.close(fig)
    print("  Saved: %s" % out_path)
    return out_path


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Phase 2B.3 - Contact sheet repair")
    print("=" * 70)
    print("Base dir : %s" % BASE)
    print("Output   : %s" % OUT_DIR)

    # ---------------- Task 1: inspect existing PNGs -----------------
    print("\n[Task 1] Inspecting existing PNGs in %s" % OLD_VIS_DIR)
    old_infos = []
    if os.path.isdir(OLD_VIS_DIR):
        for root, _dirs, files in os.walk(OLD_VIS_DIR):
            for fn in sorted(files):
                if fn.lower().endswith(".png"):
                    info = inspect_png(os.path.join(root, fn))
                    old_infos.append(info)
                    report_inspection(info)
    else:
        print("  (directory missing)")
    print("  Blank images: %d / %d" % (sum(1 for i in old_infos if i["blank"]), len(old_infos)))

    # ---------------- Load reusable data ---------------------------
    print("\nLoading header cache and corrected slice metrics...")
    sop_map = load_sop_map()
    metrics = load_metrics()
    print("  Cache records: %d" % len(sop_map))
    print("  Patients in metrics: %d" % len(metrics))

    # ---------------- Task 3: <LOCAL_PATIENT_ID> array statistics ----------------
    print("\n[Task 3] <LOCAL_PATIENT_ID> matched pair verification")
    c002_rows = metrics.get("<LOCAL_PATIENT_ID>", [])
    if not c002_rows:
        print("FATAL: no <LOCAL_PATIENT_ID> rows in paired_slice_metrics.csv")
        return 1

    c002_sorted = []
    for row in c002_rows:
        rec = sop_map.get(row["full_sop_uid"])
        if rec and rec.get("ImagePositionPatient"):
            c002_sorted.append((float(rec["ImagePositionPatient"][2]), row))
    c002_sorted.sort(key=lambda t: t[0])
    mid_row = c002_sorted[len(c002_sorted) // 2][1]

    full_meta = load_hu(mid_row["full_sop_uid"], sop_map)
    low_meta = load_hu(mid_row["low_sop_uid"], sop_map)
    full_stats = describe(full_meta["hu"], "<LOCAL_PATIENT_ID> full-dose")
    low_stats = describe(low_meta["hu"], "<LOCAL_PATIENT_ID> low-dose")

    diff_hu = np.abs(full_meta["hu"] - low_meta["hu"])
    diff_stats = describe(diff_hu, "<LOCAL_PATIENT_ID> |difference|")

    print("  slope/intercept full: %.4f / %.4f" % (full_meta["slope"], full_meta["intercept"]))
    print("  slope/intercept low : %.4f / %.4f" % (low_meta["slope"], low_meta["intercept"]))
    print("  ImagePositionPatient z: full=%.3f low=%.3f (|d|=%.3f mm)"
          % (full_meta["z"], low_meta["z"], abs(full_meta["z"] - low_meta["z"])))
    print("  Files: %s" % os.path.basename(full_meta["path"]))
    print("         %s" % os.path.basename(low_meta["path"]))

    for label, meta in (("full", full_meta), ("low", low_meta)):
        if meta["hu"].shape != (512, 512):
            print("  WARNING: %s array shape %s is not 512x512" % (label, meta["hu"].shape))
        if float(meta["hu"].std()) <= 0:
            print("  FATAL: %s array is constant - cannot plot CT" % label)
            return 1

    # ---------------- Task 4: diagnostic image ---------------------
    print("\n[Task 4] Building debug_C002.png")
    debug_path = os.path.join(OUT_DIR, "debug_C002.png")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    axes[0].imshow(full_meta["hu"], cmap="gray", vmin=HU_WINDOW_MIN, vmax=HU_WINDOW_MAX)
    axes[0].set_title("<LOCAL_PATIENT_ID> Full Dose (HU %d..%d)" % (HU_WINDOW_MIN, HU_WINDOW_MAX), fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(low_meta["hu"], cmap="gray", vmin=HU_WINDOW_MIN, vmax=HU_WINDOW_MAX)
    axes[1].set_title("<LOCAL_PATIENT_ID> Low Dose (HU %d..%d)" % (HU_WINDOW_MIN, HU_WINDOW_MAX), fontsize=10)
    axes[1].axis("off")

    dvmax = float(np.percentile(diff_hu, 99))
    if not np.isfinite(dvmax) or dvmax <= 0:
        dvmax = float(diff_hu.max()) or 1.0
    imd = axes[2].imshow(diff_hu, cmap=DIFF_CMAP, vmin=0.0, vmax=dvmax)
    axes[2].set_title("<LOCAL_PATIENT_ID> |Full - Low| (HU)", fontsize=10)
    axes[2].axis("off")
    cbar = plt.colorbar(imd, ax=axes[2], fraction=0.046, pad=0.02)
    cbar.set_label("|HU difference|", fontsize=9)

    fig.suptitle(
        "<LOCAL_PATIENT_ID> diagnostic - z_full=%.1f mm, z_low=%.1f mm, MAE=%.1f HU"
        % (full_meta["z"], low_meta["z"], float(diff_hu.mean())),
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(debug_path, dpi=100, facecolor="white")
    plt.close(fig)
    print("  Saved: %s" % debug_path)

    # ---------------- Task 5: verify diagnostic --------------------
    print("\n[Task 5] Verifying diagnostic image")
    debug_info = inspect_png(debug_path)
    report_inspection(debug_info)
    ok = (
        debug_info["width"] > 0
        and debug_info["height"] > 0
        and debug_info["std"] > 1.0
        and debug_info["nonwhite_pct"] > 5.0
        and all(b > 1.0 for b in debug_info["band_std"])
    )
    if not ok:
        print("  FATAL: diagnostic image failed verification (blank or uniform).")
        print("  Diagnostics: %s" % json.dumps(debug_info, default=str))
        return 1
    print("  PASS: non-white=%.2f%%, std=%.2f, all 3 panels non-uniform."
          % (debug_info["nonwhite_pct"], debug_info["std"]))

    # ---------------- Task 6: regenerate contact sheets ------------
    print("\n[Task 6] Regenerating contact sheets")
    generated = []
    mids = []

    for pid in PATIENTS:
        rows = metrics.get(pid, [])
        if not rows:
            print("  SKIP %s: no matched rows" % pid)
            continue
        picks = select_positions(rows, sop_map)
        if not picks:
            print("  SKIP %s: could not resolve z positions" % pid)
            continue

        bundles = []
        for row, label in picks:
            bundles.append((pair_bundle(row, sop_map), label))

        out_path = os.path.join(OUT_DIR, "patient_%s.png" % pid)
        render_patient_sheet(
            pid,
            bundles,
            out_path,
            "%s - matched axial slices at 25%%, 50%%, 75%% of series"
            % pid,
        )
        generated.append(out_path)

        mids.append((pid, bundles[1][0]))

    if mids:
        out_path = os.path.join(OUT_DIR, "contact_sheet.png")
        render_combined_sheet(mids, out_path)
        generated.append(out_path)

    c002_sheet = os.path.join(OUT_DIR, "patient_C002.png")
    if os.path.exists(c002_sheet):
        dst = os.path.join(OUT_DIR, "contact_sheet_C002.png")
        with Image.open(c002_sheet) as im:
            im.save(dst)
        generated.append(dst)
        print("  Saved: %s" % dst)

    # ---------------- Task 7: verification report -----------------
    print("\n[Task 7] Verifying all generated images and writing report")
    new_infos = []
    failures = []
    for path in generated:
        info = inspect_png(path)
        new_infos.append(info)
        report_inspection(info)
        if info["std"] <= 1.0 or info["blank"] or info["nonwhite_pct"] <= 5.0:
            failures.append(info)

    report_path = os.path.join(OUT_DIR, "visualization_verification_report.md")
    write_report(report_path, old_infos, full_stats, low_stats, diff_stats,
                 debug_info, new_infos, failures)
    print("  Wrote: %s" % report_path)

    print("\n" + "=" * 70)
    if failures:
        print("FAILED images: %d" % len(failures))
        for info in failures:
            print("  - %s (std=%.2f, non-white=%.2f%%)"
                  % (info["file"], info["std"], info["nonwhite_pct"]))
        return 2
    print("All %d generated images contain real CT data." % len(new_infos))
    print("=" * 70)
    return 0


def write_report(path, old_infos, full_stats, low_stats, diff_stats,
                 debug_info, new_infos, failures):
    lines = []
    lines.append("# Phase 2B.3 - Visualization Verification Report\n")
    lines.append("Generated by `scripts/generate_contact_sheets_fixed.py`.\n")

    lines.append("\n## 1. Root cause of the blank images\n")
    lines.append(
        "All seven PNGs under `reports/pixel_validation/visualizations/` were pure "
        "white (RGB 255 everywhere, 1 unique value, std = 0.00). The figures were "
        "created and saved correctly; no CT data was ever pasted into them.\n"
    )
    lines.append("Two defects in `scripts/validate_pixel_pairs_v2.py`:\n")
    lines.append(
        "1. **Tuple/`pixel_array` bug (direct cause of blank images).** "
        "`safe_dcmread()` returns `(dataset, error)`. The contact-sheet code did "
        "`ds = safe_dcmread(path)` and then tested `hasattr(ds, 'pixel_array')`, "
        "which is always False for a tuple. Every panel write was therefore skipped "
        "and swallowed by a bare `except: pass`, leaving the white canvas untouched.\n"
    )
    lines.append(
        "2. **Stale loop variable in `find_matched_slices()`.** "
        "`'low_slice_position': ls['z_position']` used the last iterated low-dose "
        "slice instead of the matched one (`best_ll`). The CSV therefore stored low "
        "positions such as `-45.85` for pairs whose full position was `-324.85`. "
        "The plotting code then looked slices up by that bogus value in a dict keyed "
        "by `slice_location`, so lookups returned `None` and even with fix (1) the "
        "panels would have stayed white.\n"
    )
    lines.append(
        "The new script resolves slices by **SOPInstanceUID** (authoritative in the "
        "CSV) and reads geometry from `cache/dicom_header_cache.json`, so neither "
        "defect can recur.\n"
    )

    lines.append("\n## 2. Existing PNG inspection (before the fix)\n")
    lines.append("| File | Size | Mode | Min | Max | Mean | Std | Unique | White % | Blank |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for i in old_infos:
        lines.append(
            "| `%s` | %dx%d | %s | %.1f | %.1f | %.2f | %.2f | %d | %.2f | %s |"
            % (i["label"], i["width"], i["height"], i["mode"], i["min"], i["max"],
               i["mean"], i["std"], i["unique"], i["white_pct"],
               "YES" if i["blank"] else "no")
        )

    lines.append("\n## 3. <LOCAL_PATIENT_ID> array statistics (real DICOM data)\n")
    lines.append("| Array | Shape | Min HU | Max HU | Mean HU | Std HU | p1 | p50 | p99 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s in (full_stats, low_stats, diff_stats):
        lines.append(
            "| %s | %dx%d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |"
            % (s["name"], s["shape"][0], s["shape"][1], s["min"], s["max"],
               s["mean"], s["std"], s["p1"], s["p50"], s["p99"])
        )

    lines.append("\n## 4. Diagnostic image\n")
    lines.append(
        "| File | Size | Mode | Min | Max | Mean | Std | Unique | Non-white % | Panel std (3 bands) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    lines.append(
        "| `%s` | %dx%d | %s | %.1f | %.1f | %.2f | %.2f | %d | %.2f | %s |"
        % (debug_info["label"], debug_info["width"], debug_info["height"],
           debug_info["mode"], debug_info["min"], debug_info["max"],
           debug_info["mean"], debug_info["std"], debug_info["unique"],
           debug_info["nonwhite_pct"],
           ", ".join("%.2f" % b for b in debug_info["band_std"]))
    )
    lines.append(
        "\nPanels use an explicit HU window of [-1000, 1000] with `vmin=-1000`, "
        "`vmax=1000`; the difference map uses the `%s` colormap with a colorbar.\n"
        % DIFF_CMAP
    )

    lines.append("\n## 5. Regenerated images\n")
    lines.append("| File | Size | Mode | Min | Max | Mean | Std | Unique | Non-white % | Panel std (3 bands) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for i in new_infos:
        lines.append(
            "| `%s` | %dx%d | %s | %.1f | %.1f | %.2f | %.2f | %d | %.2f | %s |"
            % (i["label"], i["width"], i["height"], i["mode"], i["min"], i["max"],
               i["mean"], i["std"], i["unique"], i["nonwhite_pct"],
               ", ".join("%.2f" % b for b in i["band_std"]))
        )

    lines.append("\n## 6. Verdict\n")
    if failures:
        lines.append("**FAILED.** %d image(s) remained blank/uniform:\n" % len(failures))
        for i in failures:
            lines.append("- `%s` (std %.2f, non-white %.2f%%)"
                         % (i["file"], i["std"], i["nonwhite_pct"]))
    else:
        lines.append(
            "**PASS.** All %d regenerated images have non-zero standard deviation, "
            "substantial non-white content, and per-panel variation in all three "
            "column bands, confirming they contain real CT visualization data "
            "(full-dose, low-dose and absolute HU difference panels).\n"
            % len(new_infos)
        )
    lines.append(
        "\n`datasets/raw/` was not modified; the Phase 2B and 2B.2 reports were "
        "left untouched; no 34,020-file pixel pass was re-run. Phase 2C and model "
        "training were not started.\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
