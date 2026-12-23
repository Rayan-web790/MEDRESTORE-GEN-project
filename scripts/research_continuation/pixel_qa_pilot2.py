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
    return arr * float(ds.RescaleSlope) + float(ds.RescaleIntercept)


def main():
    meta_path = os.path.join(ROOT, "reports/research_continuation/existing_dicoms_metadata.csv")
    mapping_path = os.path.join(ROOT, "reports/research_continuation/existing_patient_mapping.csv")

    with open(meta_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    pat_series = defaultdict(lambda: defaultdict(list))
    for r in rows:
        z = r["image_position_z"]
        z = float(z) if z not in ("", None) else None
        pat_series[r["patient_id"]][r["series_uid"]].append((z, r["file"]))

    with open(mapping_path, encoding="utf-8") as fh:
        mapping = {r["patient_id"]: r for r in csv.DictReader(fh)}

    pilot_patients = sorted(get_split_patients("val", required=True))[:3]
    for pid in pilot_patients:
        m = mapping[pid]
        full_uid = m["local_full_series_uid"]
        low_uid = m["local_low_series_uid"]
        full_list = pat_series[pid][full_uid]
        low_list = pat_series[pid][low_uid]
        full_z = {round(z, 3): (z, f) for (z, f) in full_list if z is not None}
        low_z = {round(z, 3): (z, f) for (z, f) in low_list if z is not None}
        common = sorted(set(full_z) & set(low_z))
        mid = common[len(common) // 2]
        fds = pydicom.dcmread(os.path.join(ROOT, full_z[mid][1]))
        lds = pydicom.dcmread(os.path.join(ROOT, low_z[mid][1]))
        fhu = hu(fds)
        lhu = hu(lds)
        for thr in [-990, -950, -900]:
            mask = fhu <= thr
            if mask.sum() > 0:
                md = float(np.mean(lhu[mask] - fhu[mask]))
                print(f"{pid} thr={thr} n={int(mask.sum())} mean_diff={md:.2f}")
        body = fhu > -900
        if body.sum() > 0:
            print(f"  {pid} body mean_diff={float(np.mean(lhu[body] - fhu[body])):.2f} n={int(body.sum())}")
        print(f"  {pid} full air mean (<=-990)={float(np.mean(fhu[fhu <= -990])):.1f} low air mean={float(np.mean(lhu[fhu <= -990])):.1f}")


if __name__ == "__main__":
    main()
