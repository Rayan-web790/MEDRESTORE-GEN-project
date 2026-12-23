import csv, os
import numpy as np
import pydicom
from collections import defaultdict

ROOT = "F:/MedRestore Gen project"
META = os.path.join(ROOT, "reports/research_continuation/existing_dicoms_metadata.csv")

rows = list(csv.DictReader(open(META)))
pat_series = defaultdict(lambda: defaultdict(list))
for r in rows:
    z = r['image_position_z']
    z = float(z) if z not in ('', None) else None
    pat_series[r['patient_id']][r['series_uid']].append((z, r['file'], r['series_description']))

import csv as _c
mapping = {r['patient_id']: r for r in _c.DictReader(open(os.path.join(ROOT,'reports/research_continuation/existing_patient_mapping.csv')))}

def hu(ds):
    arr = ds.pixel_array.astype(np.float64)
    slope = float(getattr(ds,'RescaleSlope',1.0))
    inter = float(getattr(ds,'RescaleIntercept',0.0))
    return arr*slope + inter, slope, inter

pilot_patients = ['<LOCAL_PATIENT_ID>','<LOCAL_PATIENT_ID>','<LOCAL_PATIENT_ID>']
for pid in pilot_patients:
    m = mapping[pid]
    full_uid = m['local_full_series_uid']
    low_uid = m['local_low_series_uid']
    full_list = pat_series[pid][full_uid]
    low_list = pat_series[pid][low_uid]
    full_z = {round(z,3): (z,f) for (z,f,_) in full_list if z is not None}
    low_z = {round(z,3): (z,f) for (z,f,_) in low_list if z is not None}
    common = sorted(set(full_z) & set(low_z))
    diffs = []
    for zr in common[:5]:
        fz = full_z[zr][1]; lz = low_z[zr][1]
        fpath = os.path.join(ROOT, fz); lpath = os.path.join(ROOT, lz)
        fds = pydicom.dcmread(fpath); lds = pydicom.dcmread(lpath)
        fhu,fs,fi = hu(fds); lhu,ls,li = hu(lds)
        mask = fhu <= -900
        if mask.sum() > 0:
            md = float(np.mean(lhu[mask]-fhu[mask]))
        else:
            md = float('nan')
        diffs.append(md)
        print(f'{pid} z={zr} outside_mean_diff={md:.3f} mask_n={int(mask.sum())} shape={fhu.shape} spacing_full={fds.PixelSpacing} spacing_low={lds.PixelSpacing}')
    arr = np.array([d for d in diffs if d==d])
    print(f'  {pid}: n={len(arr)} mean={arr.mean():.3f} min={arr.min():.3f} max={arr.max():.3f}')
