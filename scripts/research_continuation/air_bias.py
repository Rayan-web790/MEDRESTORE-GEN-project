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
    pat_series[r['patient_id']][r['series_uid']].append((z, r['file']))
import csv as _c
mapping = {r['patient_id']: r for r in _c.DictReader(open(os.path.join(ROOT,'reports/research_continuation/existing_patient_mapping.csv')))}

# aggregate over a few patients
pad_diffs=[]; air_diffs=[]; body_diffs=[]
for pid in ['<LOCAL_PATIENT_ID>','<LOCAL_PATIENT_ID>','<LOCAL_PATIENT_ID>','<LOCAL_PATIENT_ID>','<LOCAL_PATIENT_ID>']:
    m = mapping[pid]
    full_list = pat_series[pid][m['local_full_series_uid']]
    low_list = pat_series[pid][m['local_low_series_uid']]
    fz = {round(z,3):f for (z,f) in full_list if z is not None}
    lz = {round(z,3):f for (z,f) in low_list if z is not None}
    for zr in sorted(set(fz)&set(lz))[:10]:
        fds = pydicom.dcmread(os.path.join(ROOT, fz[zr])); lds = pydicom.dcmread(os.path.join(ROOT, lz[zr]))
        fhu = fds.pixel_array.astype('float64')*float(fds.RescaleSlope)+float(fds.RescaleIntercept)
        lhu = lds.pixel_array.astype('float64')*float(lds.RescaleSlope)+float(lds.RescaleIntercept)
        pad_mask = (fhu == -1024)
        real_air = (fhu > -1024) & (fhu <= -900)
        body = fhu > -900
        if pad_mask.sum()>0:
            pad_diffs.append(float(np.mean(lhu[pad_mask]-fhu[pad_mask])))
        if real_air.sum()>0:
            air_diffs.append(float(np.mean(lhu[real_air]-fhu[real_air])))
        if body.sum()>0:
            body_diffs.append(float(np.mean(lhu[body]-fhu[body])))

print('padding (exact -1024) mean diff: n=%d mean=%.3f median=%.3f std=%.3f' % (len(pad_diffs), np.mean(pad_diffs), np.median(pad_diffs), np.std(pad_diffs)))
print('real air (-1024<fhu<=-900) mean diff: n=%d mean=%.3f median=%.3f std=%.3f' % (len(air_diffs), np.mean(air_diffs), np.median(air_diffs), np.std(air_diffs)))
print('body (fhu>-900) mean diff: n=%d mean=%.3f median=%.3f std=%.3f' % (len(body_diffs), np.mean(body_diffs), np.median(body_diffs), np.std(body_diffs)))
