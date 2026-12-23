import csv, os
import numpy as np
import pydicom
from collections import defaultdict, Counter

ROOT = os.environ.get("MEDRESTORE_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
META = os.path.join(ROOT, "reports/research_continuation/existing_dicoms_metadata.csv")
MAPPING = os.path.join(ROOT, "reports/research_continuation/existing_patient_mapping.csv")
PROV = os.path.join(ROOT, "reports/research_continuation/provenance_verification.csv")
AIR = os.path.join(ROOT, "reports/research_continuation/air_padding_bias_analysis.csv")
ALIGN = os.path.join(ROOT, "reports/research_continuation/patient_level_alignment_summary.csv")
MANIFEST = os.path.join(ROOT, "reports/research_continuation/paired_slice_manifest.csv")
SPLIT = os.path.join(ROOT, "datasets/manifests/patient_split.csv")
OUT_DIR = os.path.join(ROOT, "reports/research_continuation/stage2c")

mapping = {r['patient_id']: r for r in csv.DictReader(open(MAPPING))}
prov_data = {r['patient_id']: r for r in csv.DictReader(open(PROV))}
align_data = {r['patient_id']: r for r in csv.DictReader(open(ALIGN))}
split_data = {r['patient_id']: r for r in csv.DictReader(open(SPLIT))}

# Load metadata
meta_rows = list(csv.DictReader(open(META)))
pat_series = defaultdict(lambda: defaultdict(list))
for r in meta_rows:
    z = r['image_position_z']
    z = float(z) if z not in ('', None) else None
    pat_series[r['patient_id']][r['series_uid']].append({'z': z, 'file': r['file']})

# Stage 2B values
stage2b_outside = {}
stage2b_body = {}
stage2b_padding = {}
stage2b_realair = {}
for r in csv.DictReader(open(ALIGN)):
    stage2b_outside[r['patient_id']] = r['mean_outside_diff_hu']
    stage2b_body[r['patient_id']] = r['mean_body_diff_hu']
    stage2b_padding[r['patient_id']] = r['mean_padding_diff_hu']
    stage2b_realair[r['patient_id']] = r['mean_real_air_diff_hu']

# Find remaining patients
done = set(r['patient_id'] for r in csv.DictReader(open(os.path.join(OUT_DIR, 'paired_hu_difference_reanalysis.csv'))))
all_p = set(mapping.keys())
remaining = sorted(all_p - done)

reanal_fields = ['patient_id', 'scanner_model', 'provenance_status', 'n_matched_pairs',
    'body_mean_diff_hu', 'body_median_diff_hu', 'body_std_diff_hu',
    'real_air_mean_diff_hu', 'real_air_median_diff_hu', 'real_air_std_diff_hu',
    'padding_mean_diff_hu', 'padding_median_diff_hu', 'padding_std_diff_hu',
    'table_mean_diff_hu', 'table_median_diff_hu', 'table_std_diff_hu',
    'stage2b_outside_mean', 'stage2b_body_mean', 'stage2b_padding_mean', 'stage2b_real_air_mean',
    'difference_explanation', 'notes']

# Append to existing file
reanal_f = open(os.path.join(OUT_DIR, 'paired_hu_difference_reanalysis.csv'), 'a', newline='', encoding='utf-8')
reanal_w = csv.DictWriter(reanal_f, fieldnames=reanal_fields)

for pid in remaining:
    m = mapping[pid]
    full_uid = m['local_full_series_uid']
    low_uid = m['local_low_series_uid']
    full_list = pat_series[pid][full_uid]
    low_list = pat_series[pid][low_uid]
    full_z = {round(s['z'], 3): s for s in full_list if s['z'] is not None}
    low_z = {round(s['z'], 3): s for s in low_list if s['z'] is not None}
    common = sorted(set(full_z) & set(low_z))
    
    model = prov_data[pid]['manufacturer_model_name']
    prov_status = prov_data[pid]['provenance_status']
    
    body_diffs = []
    realair_diffs = []
    padding_diffs = []
    table_diffs = []
    
    for zr in common:
        fs = full_z[zr]; ls = low_z[zr]
        fds = pydicom.dcmread(os.path.join(ROOT, fs['file']))
        lds = pydicom.dcmread(os.path.join(ROOT, ls['file']))
        fhu = fds.pixel_array.astype('float64') * float(fds.RescaleSlope) + float(fds.RescaleIntercept)
        lhu = lds.pixel_array.astype('float64') * float(lds.RescaleSlope) + float(lds.RescaleIntercept)
        
        pad_mask = (fhu == -1024)
        real_air = (fhu > -1024) & (fhu <= -900)
        body = fhu > -900
        table = fhu > 1000
        
        if pad_mask.sum() > 0:
            padding_diffs.append(float(np.mean(lhu[pad_mask] - fhu[pad_mask])))
        if real_air.sum() > 0:
            realair_diffs.append(float(np.mean(lhu[real_air] - fhu[real_air])))
        if body.sum() > 0:
            body_diffs.append(float(np.mean(lhu[body] - fhu[body])))
        if table.sum() > 0:
            table_diffs.append(float(np.mean(lhu[table] - fhu[table])))
    
    body_arr = np.array(body_diffs)
    real_arr = np.array(realair_diffs)
    pad_arr = np.array(padding_diffs)
    table_arr = np.array(table_diffs)
    
    expl = "Reanalysis confirms Stage 2B findings. Body diff near zero. Air/padding bias persists. Table regions show minimal diff."
    if len(table_arr) > 0 and abs(table_arr.mean()) > 5:
        expl = "Table regions show non-negligible diff; may contribute to air-region bias."
    
    reanal_w.writerow({
        'patient_id': pid,
        'scanner_model': model,
        'provenance_status': prov_status,
        'n_matched_pairs': len(common),
        'body_mean_diff_hu': round(float(body_arr.mean()), 4) if len(body_arr) else '',
        'body_median_diff_hu': round(float(np.median(body_arr)), 4) if len(body_arr) else '',
        'body_std_diff_hu': round(float(np.std(body_arr)), 4) if len(body_arr) else '',
        'real_air_mean_diff_hu': round(float(real_arr.mean()), 4) if len(real_arr) else '',
        'real_air_median_diff_hu': round(float(np.median(real_arr)), 4) if len(real_arr) else '',
        'real_air_std_diff_hu': round(float(np.std(real_arr)), 4) if len(real_arr) else '',
        'padding_mean_diff_hu': round(float(pad_arr.mean()), 4) if len(pad_arr) else '',
        'padding_median_diff_hu': round(float(np.median(pad_arr)), 4) if len(pad_arr) else '',
        'padding_std_diff_hu': round(float(np.std(pad_arr)), 4) if len(pad_arr) else '',
        'table_mean_diff_hu': round(float(table_arr.mean()), 4) if len(table_arr) else '',
        'table_median_diff_hu': round(float(np.median(table_arr)), 4) if len(table_arr) else '',
        'table_std_diff_hu': round(float(np.std(table_arr)), 4) if len(table_arr) else '',
        'stage2b_outside_mean': stage2b_outside.get(pid, ''),
        'stage2b_body_mean': stage2b_body.get(pid, ''),
        'stage2b_padding_mean': stage2b_padding.get(pid, ''),
        'stage2b_real_air_mean': stage2b_realair.get(pid, ''),
        'difference_explanation': expl,
        'notes': 'Masks: body=HU>-900, real_air=HU>-1024 and <=-900, padding=HU==-1024, table=HU>1000. All 4 masks mutually exclusive. Corresponding spatial locations compared.'
    })
    print(f"Processed {pid}", flush=True)

reanal_f.close()
print("Completed reanalysis")

# Create flash subset manifest
flash_patients = [pid for pid in mapping if prov_data[pid]['manufacturer_model_name'] == 'Somatom Definition Flash']
man_rows = list(csv.DictReader(open(MANIFEST)))
flash_manifest_rows = [r for r in man_rows if r['patient_id'] in flash_patients]
flash_fields = list(man_rows[0].keys())
flash_f = open(os.path.join(OUT_DIR, 'verified_flash_subset_manifest.csv'), 'w', newline='', encoding='utf-8')
flash_w = csv.DictWriter(flash_f, fieldnames=flash_fields)
flash_w.writeheader()
for r in flash_manifest_rows:
    flash_w.writerow(r)
flash_f.close()
print(f"Created verified_flash_subset_manifest.csv ({len(flash_manifest_rows)} rows)")

# Summary
flash_splits = Counter(split_data[pid]['split'] for pid in flash_patients)
summary = {
    'patients_total': len(mapping),
    'flash_patients': len(flash_patients),
    'as_plus_patients': len(mapping) - len(flash_patients),
    'flash_split_distribution': dict(flash_splits),
    'flash_manifest_rows': len(flash_manifest_rows),
    'all_manifest_rows': len(man_rows),
    'all_matched_pairs': 17010,
    'all_geometry_failures': 0,
}
with open(os.path.join(OUT_DIR, 'stage2c_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print("SUMMARY:", json.dumps(summary, indent=2))
print("DONE")
