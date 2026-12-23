import csv
import os
import sys
from collections import defaultdict

import numpy as np
import pydicom

ROOT = os.environ.get("MEDRESTORE_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.phase4.data.split_loader import get_split_patients


def hu(ds):
    arr = ds.pixel_array.astype(np.float64)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    inter = float(getattr(ds, "RescaleIntercept", 0.0))
    return arr * slope + inter, slope, inter


def main():
    meta_path = os.path.join(ROOT, "reports/research_continuation/existing_dicoms_metadata.csv")
    mapping_path = os.path.join(ROOT, "reports/research_continuation/existing_patient_mapping.csv")

    with open(meta_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    pat_series = defaultdict(lambda: defaultdict(list))
    for r in rows:
        z = r["image_position_z"]
        z = float(z) if z not in ("", None) else None
        pat_series[r["patient_id"]][r["series_uid"]].append((z, r["file"], r["series_description"]))

    with open(mapping_path, encoding="utf-8") as fh:
        mapping = {r["patient_id"]: r for r in csv.DictReader(fh)}

    pilot_patients = sorted(get_split_patients("val", required=True))[:3]
    for pid in pilot_patients:
        m = mapping[pid]
        full_uid = m["local_full_series_uid"]
        low_uid = m["local_low_series_uid"]
        full_list = pat_series[pid][full_uid]
        low_list = pat_series[pid][low_uid]
        full_z = {round(z, 3): (z, f) for (z, f, _) in full_list if z is not None}
        low_z = {round(z, 3): (z, f) for (z, f, _) in low_list if z is not None}
        common = sorted(set(full_z) & set(low_z))
        diffs = []
        for zr in common[:5]:
            fz = full_z[zr][1]
            lz = low_z[zr][1]
            fds = pydicom.dcmread(os.path.join(ROOT, fz))
            lds = pydicom.dcmread(os.path.join(ROOT, lz))
            fhu, _, _ = hu(fds)
            lhu, _, _ = hu(lds)
            mask = fhu <= -900
            md = float(np.mean(lhu[mask] - fhu[mask])) if mask.sum() > 0 else float("nan")
            diffs.append(md)
        print(f"{pid}: common={len(common)} diffs[:5]={[round(x, 2) for x in diffs]}")


if __name__ == "__main__":
    main()
