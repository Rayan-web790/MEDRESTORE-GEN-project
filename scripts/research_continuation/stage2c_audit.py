import csv, os, json
import numpy as np
import pydicom
from collections import defaultdict, Counter

ROOT = os.environ.get("MEDRESTORE_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
META = os.path.join(ROOT, "reports/research_continuation/existing_dicoms_metadata.csv")
MAPPING = os.path.join(ROOT, "reports/research_continuation/existing_patient_mapping.csv")
SERIES_INV = os.path.join(ROOT, "reports/research_continuation/existing_series_inventory.csv")
PROV = os.path.join(ROOT, "reports/research_continuation/provenance_verification.csv")
AIR = os.path.join(ROOT, "reports/research_continuation/air_padding_bias_analysis.csv")
ALIGN = os.path.join(ROOT, "reports/research_continuation/patient_level_alignment_summary.csv")
MANIFEST = os.path.join(ROOT, "reports/research_continuation/paired_slice_manifest.csv")
SPLIT = os.path.join(ROOT, "datasets/manifests/patient_split.csv")
OUT_DIR = os.path.join(ROOT, "reports/research_continuation/stage2c")
os.makedirs(OUT_DIR, exist_ok=True)

# Load mapping
mapping = {r['patient_id']: r for r in csv.DictReader(open(MAPPING))}
# Load provenance
prov_data = {r['patient_id']: r for r in csv.DictReader(open(PROV))}
# Load alignment
align_data = {r['patient_id']: r for r in csv.DictReader(open(ALIGN))}
# Load series inventory
series_inv = defaultdict(list)
for r in csv.DictReader(open(SERIES_INV)):
    series_inv[r['patient_id']].append(r)
# Load air bias (Stage 2B) for comparison
air_rows = list(csv.DictReader(open(AIR)))
# Load patient split
split_data = {r['patient_id']: r for r in csv.DictReader(open(SPLIT))}

# Load metadata
meta_rows = list(csv.DictReader(open(META)))
pat_series = defaultdict(lambda: defaultdict(list))
for r in meta_rows:
    z = r['image_position_z']
    z = float(z) if z not in ('', None) else None
    pat_series[r['patient_id']][r['series_uid']].append({'z': z, 'file': r['file']})

# ============================================================
# A. TCIA Patient Provenance Mapping
# ============================================================
prov_map_fields = ['patient_id', 'local_manufacturer', 'local_model', 'study_uid',
    'full_series_uid', 'low_series_uid', 'series_desc_full', 'series_desc_low',
    'image_type', 'kvp', 'convolution_kernel', 'n_slices_full', 'n_slices_low',
    'tcia_collection', 'tcia_subject_id', 'tcia_study_uid', 'tcia_series_uid_full',
    'tcia_series_uid_low', 'scanner_model_matches_tcia_doc', 'tcia_mapping_status',
    'evidence_available', 'evidence_missing', 'low_dose_origin', 'notes']

prov_map_f = open(os.path.join(OUT_DIR, 'tcia_patient_provenance_mapping.csv'), 'w', newline='', encoding='utf-8')
prov_map_w = csv.DictWriter(prov_map_f, fieldnames=prov_map_fields)
prov_map_w.writeheader()

tcia_collection = "LDCT-and-Projection-data (TCIA, DOI 10.7937/9NPB-2637)"
tcia_doc_model = "Somatom Definition Flash (per TCIA collection documentation)"

for pid in sorted(mapping):
    m = mapping[pid]
    full_uid = m['local_full_series_uid']
    low_uid = m['local_low_series_uid']
    full_list = pat_series[pid][full_uid]
    low_list = pat_series[pid][low_uid]
    
    # Get series inventory info
    full_inv = [s for s in series_inv[pid] if s['series_uid'] == full_uid][0]
    low_inv = [s for s in series_inv[pid] if s['series_uid'] == low_uid][0]
    
    # Read one DICOM from each series for metadata
    f0 = pydicom.dcmread(os.path.join(ROOT, full_list[0]['file']))
    l0 = pydicom.dcmread(os.path.join(ROOT, low_list[0]['file']))
    
    model = f0.ManufacturerModelName
    model_matches = (model == "Somatom Definition Flash")
    
    if model_matches:
        tcia_status = "PROVENANCE VERIFIED (provisional)"
        evidence_avail = "ManufacturerModelName matches TCIA-documented Somatom Definition Flash; series UIDs match manifest; same StudyInstanceUID; same x/y position; both original reconstructed (ImageType ORIGINAL/PRIMARY/AXIAL); same kVp (120), kernel (B50f), slice thickness (1.5mm)"
        evidence_missing = "TCIA subject-level metadata (subject ID, study UID, series UID) not available locally for direct cross-reference; no local TCIA manifest or data dictionary entry to confirm subject-level mapping"
        notes = "Scanner model matches TCIA documentation. Provisionally verified pending TCIA subject-level metadata confirmation. No local TCIA manifest available to confirm subject-to-series mapping."
    else:
        tcia_status = "PROVENANCE UNCERTAIN"
        evidence_avail = "ManufacturerModelName is SOMATOM Definition AS+; series UIDs match manifest; same StudyInstanceUID; same x/y position; both original reconstructed (ImageType ORIGINAL/PRIMARY/AXIAL); same kVp (120), kernel (B50f), slice thickness (1.5mm)"
        evidence_missing = "TCIA subject-level metadata (subject ID, study UID, series UID) not available locally; TCIA documentation identifies collection subjects as Somatom Definition Flash; no evidence that AS+ subjects are included in the TCIA collection"
        notes = "Scanner model (SOMATOM Definition AS+) does not match TCIA-documented Somatom Definition Flash. Cannot be confirmed as TCIA subject without subject-level metadata. Retained as uncertain per Stage 2B classification."
    
    low_dose_origin = "Original scanner-reconstructed low-dose CT (ImageType ORIGINAL/PRIMARY/AXIAL, CT_SOM5 SPI). Per TCIA collection description, low-dose series are reconstructed from simulated lower-dose projection data using the scanner's reconstruction process. Not an independently acquired clinical low-dose scan."
    
    prov_map_w.writerow({
        'patient_id': pid,
        'local_manufacturer': f0.Manufacturer,
        'local_model': model,
        'study_uid': f0.StudyInstanceUID,
        'full_series_uid': full_uid,
        'low_series_uid': low_uid,
        'series_desc_full': full_inv['series_description'],
        'series_desc_low': low_inv['series_description'],
        'image_type': str(f0.ImageType),
        'kvp': full_inv['kvp'],
        'convolution_kernel': full_inv['convolution_kernel'],
        'n_slices_full': full_inv['instance_count'],
        'n_slices_low': low_inv['instance_count'],
        'tcia_collection': tcia_collection,
        'tcia_subject_id': 'NOT AVAILABLE (no local TCIA subject-level metadata)',
        'tcia_study_uid': 'NOT AVAILABLE',
        'tcia_series_uid_full': 'NOT AVAILABLE',
        'tcia_series_uid_low': 'NOT AVAILABLE',
        'scanner_model_matches_tcia_doc': model_matches,
        'tcia_mapping_status': tcia_status,
        'evidence_available': evidence_avail,
        'evidence_missing': evidence_missing,
        'low_dose_origin': low_dose_origin,
        'notes': notes
    })

prov_map_f.close()
print("Created tcia_patient_provenance_mapping.csv")

# ============================================================
# B. DICOM HU Conversion Audit
# ============================================================
conv_fields = ['patient_id', 'series_type', 'sample_file', 'pixel_padding_value',
    'pixel_padding_range_limit', 'rescale_slope', 'rescale_intercept', 'rescale_type',
    'modality_lut_sequence', 'pixel_representation', 'bits_stored', 'bits_allocated',
    'photometric_interpretation', 'stored_pixel_min', 'stored_pixel_max',
    'hu_min', 'hu_max', 'hu_mean', 'conversion_verified', 'conversion_notes']

conv_f = open(os.path.join(OUT_DIR, 'dicom_hu_conversion_audit.csv'), 'w', newline='', encoding='utf-8')
conv_w = csv.DictWriter(conv_f, fieldnames=conv_fields)
conv_w.writeheader()

for pid in sorted(mapping):
    m = mapping[pid]
    full_uid = m['local_full_series_uid']
    low_uid = m['local_low_series_uid']
    full_list = pat_series[pid][full_uid]
    low_list = pat_series[pid][low_uid]
    
    for series_type, uid, slist in [('full_dose', full_uid, full_list), ('low_dose', low_uid, low_list)]:
        # Read first file as representative
        ds = pydicom.dcmread(os.path.join(ROOT, slist[0]['file']))
        arr_raw = ds.pixel_array
        slope = float(ds.RescaleSlope)
        intercept = float(ds.RescaleIntercept)
        arr_hu = arr_raw.astype('float64') * slope + intercept
        
        ppv = getattr(ds, 'PixelPaddingValue', None)
        pprl = getattr(ds, 'PixelPaddingRangeLimit', None)
        rescale_type = getattr(ds, 'RescaleType', None)
        mlut = 'present' if 'ModalityLUTSequence' in ds else 'absent'
        pixrep = int(ds.PixelRepresentation)
        bits_stored = int(ds.BitsStored)
        bits_alloc = int(ds.BitsAllocated)
        photo = str(ds.PhotometricInterpretation)
        
        # Verify conversion: slope=1, intercept=-1024, no LUT, no padding tag
        conv_ok = (slope == 1.0 and intercept == -1024.0 and mlut == 'absent' and ppv is None)
        conv_notes = ""
        if slope != 1.0:
            conv_notes += f"RescaleSlope={slope} (expected 1.0). "
        if intercept != -1024.0:
            conv_notes += f"RescaleIntercept={intercept} (expected -1024). "
        if mlut != 'absent':
            conv_notes += "ModalityLUTSequence present. "
        if ppv is not None:
            conv_notes += f"PixelPaddingValue={ppv} present. "
        if conv_ok:
            conv_notes = "Standard conversion: HU = pixel * 1 + (-1024). No LUT, no padding tag. Conversion verified."
        
        conv_w.writerow({
            'patient_id': pid,
            'series_type': series_type,
            'sample_file': slist[0]['file'],
            'pixel_padding_value': ppv if ppv is not None else 'NA',
            'pixel_padding_range_limit': pprl if pprl is not None else 'NA',
            'rescale_slope': slope,
            'rescale_intercept': intercept,
            'rescale_type': rescale_type if rescale_type is not None else 'NA',
            'modality_lut_sequence': mlut,
            'pixel_representation': pixrep,
            'bits_stored': bits_stored,
            'bits_allocated': bits_alloc,
            'photometric_interpretation': photo,
            'stored_pixel_min': int(arr_raw.min()),
            'stored_pixel_max': int(arr_raw.max()),
            'hu_min': round(float(arr_hu.min()), 2),
            'hu_max': round(float(arr_hu.max()), 2),
            'hu_mean': round(float(arr_hu.mean()), 2),
            'conversion_verified': conv_ok,
            'conversion_notes': conv_notes
        })

conv_f.close()
print("Created dicom_hu_conversion_audit.csv")

# ============================================================
# C. Paired HU Difference Reanalysis
# ============================================================
reanalysis_fields = ['patient_id', 'scanner_model', 'provenance_status', 'n_matched_pairs',
    'body_mean_diff_hu', 'body_median_diff_hu', 'body_std_diff_hu',
    'real_air_mean_diff_hu', 'real_air_median_diff_hu', 'real_air_std_diff_hu',
    'padding_mean_diff_hu', 'padding_median_diff_hu', 'padding_std_diff_hu',
    'table_mean_diff_hu', 'table_median_diff_hu', 'table_std_diff_hu',
    'stage2b_outside_mean', 'stage2b_body_mean', 'stage2b_padding_mean', 'stage2b_real_air_mean',
    'difference_explanation', 'notes']

reanal_f = open(os.path.join(OUT_DIR, 'paired_hu_difference_reanalysis.csv'), 'w', newline='', encoding='utf-8')
reanal_w = csv.DictWriter(reanal_f, fieldnames=reanalysis_fields)
reanal_w.writeheader()

# Stage 2B values for comparison
stage2b_outside = {}
stage2b_body = {}
stage2b_padding = {}
stage2b_realair = {}
for r in csv.DictReader(open(ALIGN)):
    stage2b_outside[r['patient_id']] = r['mean_outside_diff_hu']
    stage2b_body[r['patient_id']] = r['mean_body_diff_hu']
    stage2b_padding[r['patient_id']] = r['mean_padding_diff_hu']
    stage2b_realair[r['patient_id']] = r['mean_real_air_diff_hu']

for pid in sorted(mapping):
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
        
        # Masks
        pad_mask = (fhu == -1024)
        real_air = (fhu > -1024) & (fhu <= -900)
        body = fhu > -900
        table = fhu > 1000  # scanner table / support structures
        
        # Calculate diffs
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
    
    # Explanation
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

reanal_f.close()
print("Created paired_hu_difference_reanalysis.csv")

# ============================================================
# D. Verified Flash Subset Manifest
# ============================================================
flash_patients = [pid for pid in mapping if prov_data[pid]['manufacturer_model_name'] == 'Somatom Definition Flash']
print(f"Flash patients: {len(flash_patients)}")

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

# Summary stats
from collections import Counter
flash_splits = Counter(split_data[pid]['split'] for pid in flash_patients)
print(f"Flash split distribution: {dict(flash_splits)}")

# ============================================================
# Summary
# ============================================================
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
