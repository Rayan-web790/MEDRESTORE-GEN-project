import pydicom, glob, os
from collections import Counter, defaultdict
files = sorted(glob.glob('datasets/raw/*.dcm'))
desc = Counter()
man = Counter()
patients = set()
series = defaultdict(set)
for i, f in enumerate(files):
    try:
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        pid = str(getattr(ds, 'PatientID', ''))
        patients.add(pid)
        desc[str(getattr(ds, 'SeriesDescription', ''))] += 1
        man[str(getattr(ds, 'Manufacturer', ''))] += 1
        series[pid].add(str(getattr(ds, 'SeriesInstanceUID', '')))
    except Exception as e:
        print("ERR", f, e)
    if i % 5000 == 0:
        print(i, len(files))
print("files", len(files))
print("patients", len(patients))
print("descriptions")
for k,v in desc.items():
    print(repr(k), v)
print("manufacturers")
for k,v in man.items():
    print(repr(k), v)
print("patients with series counts", len(series))
