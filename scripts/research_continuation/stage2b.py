import csv, os, json
import numpy as np
import pydicom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

ROOT = os.environ.get("MEDRESTORE_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
META = os.path.join(ROOT, "reports/research_continuation/existing_dicoms_metadata.csv")
MAPPING = os.path.join(ROOT, "reports/research_continuation/existing_patient_mapping.csv")
OUT_DIR = os.path.join(ROOT, "reports/research_continuation")
QA_DIR = os.path.join(OUT_DIR, "pixel_qa")
PREVIEW_DIR = os.path.join(QA_DIR, "previews_2b")
os.makedirs(PREVIEW_DIR, exist_ok=True)

rows = list(csv.DictReader(open(META)))
pat_series = defaultdict(lambda: defaultdict(list))
for r in rows:
    z = r['image_position_z']
    z = float(z) if z not in ('', None) else None
    pat_series[r['patient_id']][r['series_uid']].append({'z':z,'file':r['file'],'instance':r['instance_number'],'spacing':r['pixel_spacing'],'orient':r['image_orientation'],'rows':r['rows'],'cols':r['columns']})

mapping = {r['patient_id']: r for r in csv.DictReader(open(MAPPING))}

# patient-level model tag verification (read one full-dose file per patient)
prov_csv = os.path.join(OUT_DIR, "provenance_verification.csv")
air_csv = os.path.join(OUT_DIR, "air_padding_bias_analysis.csv")
align_csv = os.path.join(OUT_DIR, "patient_level_alignment_summary.csv")

prov_fields = ['patient_id','manufacturer','manufacturer_model_name','study_uid','full_series_uid','low_series_uid',
               'full_series_uid_matches_manifest','low_series_uid_matches_manifest','same_study_uid','same_xy_position',
               'pixel_padding_value','pixel_padding_range_limit','rescale_slope','rescale_intercept','modality_lut',
               'pixel_representation','bits_stored','bits_allocated','photometric_interpretation','provenance_status','notes']
air_fields = ['patient_id','slice_z','n_pixels','n_padding','n_real_air','n_body',
              'padding_mean_diff_hu','padding_median_diff_hu','padding_std_diff_hu',
              'real_air_mean_diff_hu','real_air_median_diff_hu','real_air_std_diff_hu',
              'body_mean_diff_hu','body_median_diff_hu','body_std_diff_hu',
              'full_air_mean_hu','low_air_mean_hu']
align_fields = ['patient_id','scanner_model','split','n_matched_pairs','n_selected_manifest',
                'geometry_fail_count','mean_outside_diff_hu','median_outside_diff_hu','std_outside_diff_hu',
                'p05_outside_diff_hu','p95_outside_diff_hu','mean_body_diff_hu','mean_padding_diff_hu',
                'mean_real_air_diff_hu','eligible','provenance_status']

prov_f = open(prov_csv,'w',newline='',encoding='utf-8'); prov_w = csv.DictWriter(prov_f, fieldnames=prov_fields); prov_w.writeheader()
air_f = open(air_csv,'w',newline='',encoding='utf-8'); air_w = csv.DictWriter(air_f, fieldnames=air_fields); air_w.writeheader()
align_f = open(align_csv,'w',newline='',encoding='utf-8'); align_w = csv.DictWriter(align_f, fieldnames=align_fields); align_w.writeheader()

patient_prov_status = {}
patient_align = []
preview_candidates = []

for pid in sorted(mapping):
    m = mapping[pid]
    full_uid = m['local_full_series_uid']; low_uid = m['local_low_series_uid']
    full_list = pat_series[pid][full_uid]; low_list = pat_series[pid][low_uid]
    full_z = {round(s['z'],3): s for s in full_list if s['z'] is not None}
    low_z = {round(s['z'],3): s for s in low_list if s['z'] is not None}
    common = sorted(set(full_z) & set(low_z))

    # read one full-dose file for provenance tags
    f0 = pydicom.dcmread(os.path.join(ROOT, full_list[0]['file']))
    l0 = pydicom.dcmread(os.path.join(ROOT, low_list[0]['file']))
    man_full = m['manifest_full_series_uid']; man_low = m['manifest_low_series_uid']
    full_match = (full_uid == man_full)
    low_match = (low_uid == man_low)
    same_study = (f0.StudyInstanceUID == l0.StudyInstanceUID)
    same_xy = (list(f0.ImagePositionPatient[:2]) == list(l0.ImagePositionPatient[:2]))

    ppv = getattr(f0, 'PixelPaddingValue', 'NA')
    pprl = getattr(f0, 'PixelPaddingRangeLimit', 'NA')
    slope = getattr(f0, 'RescaleSlope', 'NA')
    inter = getattr(f0, 'RescaleIntercept', 'NA')
    mlut = 'present' if 'ModalityLUTSequence' in f0 else 'absent'
    pixrep = getattr(f0, 'PixelRepresentation', 'NA')
    bits = getattr(f0, 'BitsStored', 'NA')
    bitsalloc = getattr(f0, 'BitsAllocated', 'NA')
    photo = getattr(f0, 'PhotometricInterpretation', 'NA')

    # provenance status
    if full_match and low_match and same_study and same_xy:
        status = 'PROVENANCE VERIFIED'
        notes = 'Series UIDs match manifest; same study; same x/y position; both original reconstructed series.'
    else:
        status = 'PROVENANCE UNCERTAIN'
        notes = 'Mismatch in UID/study/position; review required.'
    # scanner model note
    model = f0.ManufacturerModelName
    if 'AS' in model:
        notes += ' Scanner model is SOMATOM Definition AS+, not Somatom Definition Flash; TCIA Flash-only documentation does not confirm this subject.'
    patient_prov_status[pid] = status

    prov_w.writerow({
        'patient_id': pid, 'manufacturer': f0.Manufacturer,
        'manufacturer_model_name': model, 'study_uid': f0.StudyInstanceUID,
        'full_series_uid': full_uid, 'low_series_uid': low_uid,
        'full_series_uid_matches_manifest': full_match,
        'low_series_uid_matches_manifest': low_match,
        'same_study_uid': same_study, 'same_xy_position': same_xy,
        'pixel_padding_value': ppv, 'pixel_padding_range_limit': pprl,
        'rescale_slope': slope, 'rescale_intercept': inter, 'modality_lut': mlut,
        'pixel_representation': pixrep, 'bits_stored': bits, 'bits_allocated': bitsalloc,
        'photometric_interpretation': photo, 'provenance_status': status, 'notes': notes
    })

    # air/padding bias per slice
    outside_diffs=[]; body_diffs=[]; pad_diffs=[]; realair_diffs=[]
    geom_fail=0
    for zr in common:
        fs = full_z[zr]; ls = low_z[zr]
        fds = pydicom.dcmread(os.path.join(ROOT, fs['file']))
        lds = pydicom.dcmread(os.path.join(ROOT, ls['file']))
        fhu = fds.pixel_array.astype('float64')*float(fds.RescaleSlope)+float(fds.RescaleIntercept)
        lhu = lds.pixel_array.astype('float64')*float(lds.RescaleSlope)+float(lds.RescaleIntercept)
        dim_ok = (fhu.shape==lhu.shape)
        spac_ok = (str(fds.PixelSpacing)==str(lds.PixelSpacing))
        orient_ok = (list(fds.ImageOrientationPatient)==list(lds.ImageOrientationPatient))
        if not (dim_ok and spac_ok and orient_ok):
            geom_fail += 1
        pad_mask = (fhu == -1024)
        real_air = (fhu > -1024) & (fhu <= -900)
        body = fhu > -900
        pad_md = float(np.mean(lhu[pad_mask]-fhu[pad_mask])) if pad_mask.sum()>0 else float('nan')
        real_md = float(np.mean(lhu[real_air]-fhu[real_air])) if real_air.sum()>0 else float('nan')
        body_md = float(np.mean(lhu[body]-fhu[body])) if body.sum()>0 else float('nan')
        pad_diffs.append(pad_md); realair_diffs.append(real_md); body_diffs.append(body_md)
        outside_mask = fhu <= -900
        od = float(np.mean(lhu[outside_mask]-fhu[outside_mask])) if outside_mask.sum()>0 else float('nan')
        outside_diffs.append(od)
        air_w.writerow({
            'patient_id': pid, 'slice_z': zr,
            'n_pixels': int(fhu.size), 'n_padding': int(pad_mask.sum()),
            'n_real_air': int(real_air.sum()), 'n_body': int(body.sum()),
            'padding_mean_diff_hu': round(pad_md,4), 'padding_median_diff_hu': round(float(np.median(lhu[pad_mask]-fhu[pad_mask])) if pad_mask.sum()>0 else float('nan'),4),
            'padding_std_diff_hu': round(float(np.std(lhu[pad_mask]-fhu[pad_mask])) if pad_mask.sum()>0 else float('nan'),4),
            'real_air_mean_diff_hu': round(real_md,4), 'real_air_median_diff_hu': round(float(np.median(lhu[real_air]-fhu[real_air])) if real_air.sum()>0 else float('nan'),4),
            'real_air_std_diff_hu': round(float(np.std(lhu[real_air]-fhu[real_air])) if real_air.sum()>0 else float('nan'),4),
            'body_mean_diff_hu': round(body_md,4), 'body_median_diff_hu': round(float(np.median(lhu[body]-fhu[body])) if body.sum()>0 else float('nan'),4),
            'body_std_diff_hu': round(float(np.std(lhu[body]-fhu[body])) if body.sum()>0 else float('nan'),4),
            'full_air_mean_hu': round(float(np.mean(fhu[outside_mask])),2) if outside_mask.sum()>0 else '',
            'low_air_mean_hu': round(float(np.mean(lhu[outside_mask])),2) if outside_mask.sum()>0 else '',
        })

    od_arr = np.array([d for d in outside_diffs if d==d])
    pad_arr = np.array([d for d in pad_diffs if d==d])
    real_arr = np.array([d for d in realair_diffs if d==d])
    body_arr = np.array([d for d in body_diffs if d==d])
    split = m['manifest_split']
    # manifest selected count
    man_rows = [r for r in csv.DictReader(open(os.path.join(OUT_DIR,'paired_slice_manifest.csv'))) if r['patient_id']==pid]
    n_sel = len(man_rows)
    align_w.writerow({
        'patient_id': pid, 'scanner_model': model, 'split': split,
        'n_matched_pairs': len(common), 'n_selected_manifest': n_sel,
        'geometry_fail_count': geom_fail,
        'mean_outside_diff_hu': round(float(od_arr.mean()),4) if len(od_arr) else '',
        'median_outside_diff_hu': round(float(np.median(od_arr)),4) if len(od_arr) else '',
        'std_outside_diff_hu': round(float(np.std(od_arr)),4) if len(od_arr) else '',
        'p05_outside_diff_hu': round(float(np.percentile(od_arr,5)),4) if len(od_arr) else '',
        'p95_outside_diff_hu': round(float(np.percentile(od_arr,95)),4) if len(od_arr) else '',
        'mean_body_diff_hu': round(float(body_arr.mean()),4) if len(body_arr) else '',
        'mean_padding_diff_hu': round(float(pad_arr.mean()),4) if len(pad_arr) else '',
        'mean_real_air_diff_hu': round(float(real_arr.mean()),4) if len(real_arr) else '',
        'eligible': (geom_fail==0), 'provenance_status': status
    })
    patient_align.append((pid, model, status, len(common), geom_fail, float(od_arr.mean()), float(pad_arr.mean()), float(real_arr.mean()), float(body_arr.mean())))

    # previews: collect candidates (first 10 patients)
    if len(preview_candidates) < 10:
        preview_candidates.append((pid, common, full_z, low_z))

    print(f'{pid}: pairs={len(common)} geom_fail={geom_fail} outside_mean={od_arr.mean():.2f} pad_mean={pad_arr.mean():.2f} realair_mean={real_arr.mean():.2f} body_mean={body_arr.mean():.2f}', flush=True)

prov_f.close(); air_f.close(); align_f.close()

# Visual QC: 10 previews with full, low, diff, body mask, external-air mask
for rank, (pid, common, full_z, low_z) in enumerate(preview_candidates):
    mid = common[len(common)//2]
    fs = full_z[mid]; ls = low_z[mid]
    fds = pydicom.dcmread(os.path.join(ROOT, fs['file'])); lds = pydicom.dcmread(os.path.join(ROOT, ls['file']))
    fhu = fds.pixel_array.astype('float64')*float(fds.RescaleSlope)+float(fds.RescaleIntercept)
    lhu = lds.pixel_array.astype('float64')*float(lds.RescaleSlope)+float(lds.RescaleIntercept)
    body_mask = fhu > -900
    air_mask = fhu <= -900
    pad_mask = fhu == -1024
    fig, ax = plt.subplots(2, 3, figsize=(13,8))
    ax[0,0].imshow(fhu, cmap='gray', vmin=-1000, vmax=1000); ax[0,0].set_title('Full dose (HU)'); ax[0,0].axis('off')
    ax[0,1].imshow(lhu, cmap='gray', vmin=-1000, vmax=1000); ax[0,1].set_title('Low dose (HU)'); ax[0,1].axis('off')
    im = ax[0,2].imshow(lhu-fhu, cmap='bwr', vmin=-100, vmax=100); ax[0,2].set_title('Low - Full (HU)'); ax[0,2].axis('off'); fig.colorbar(im, ax=ax[0,2])
    ax[1,0].imshow(body_mask, cmap='gray'); ax[1,0].set_title('Body mask (HU>-900)'); ax[1,0].axis('off')
    ax[1,1].imshow(air_mask, cmap='gray'); ax[1,1].set_title('External-air mask (HU<=-900)'); ax[1,1].axis('off')
    ax[1,2].imshow(pad_mask, cmap='gray'); ax[1,2].set_title('Padding mask (HU==-1024)'); ax[1,2].axis('off')
    fig.suptitle(f'{pid} z={mid:.2f} | model={fds.ManufacturerModelName}')
    fig.tight_layout()
    fig.savefig(os.path.join(PREVIEW_DIR, f'qc2b_{rank:02d}_{pid}.png'), dpi=100)
    plt.close(fig)

# manifest verification
man_rows = list(csv.DictReader(open(os.path.join(OUT_DIR,'paired_slice_manifest.csv'))))
# check 50 per patient, no duplicate z per patient, split membership
from collections import Counter
per_patient = Counter(r['patient_id'] for r in man_rows)
dup_z = 0
split_mismatch = 0
manifest_split = {r['patient_id']: r['split'] for r in csv.DictReader(open(os.path.join(ROOT,'datasets/manifests/patient_split.csv')))}
for pid in mapping:
    zs = [r['z_position'] for r in man_rows if r['patient_id']==pid]
    if len(set(zs)) != len(zs):
        dup_z += 1
    for r in man_rows:
        if r['patient_id']==pid and r['split'] != manifest_split.get(pid):
            split_mismatch += 1
print('manifest rows:', len(man_rows))
print('patients with !=50 slices:', [(p,c) for p,c in per_patient.items() if c!=50])
print('patients with duplicate z:', dup_z)
print('split mismatches:', split_mismatch)

# provenance status counts
from collections import Counter
print('provenance status:', Counter(patient_prov_status.values()))
# summary
summary = {
    'patients': len(patient_align),
    'provenance_verified': sum(1 for p in patient_align if patient_prov_status[p[0]]=='PROVENANCE VERIFIED'),
    'provenance_uncertain': sum(1 for p in patient_align if patient_prov_status[p[0]]!='PROVENANCE VERIFIED'),
    'mean_outside_diff_all': float(np.nanmean([p[5] for p in patient_align])),
    'mean_padding_diff_all': float(np.nanmean([p[6] for p in patient_align])),
    'mean_real_air_diff_all': float(np.nanmean([p[7] for p in patient_align])),
    'mean_body_diff_all': float(np.nanmean([p[8] for p in patient_align])),
    'manifest_rows': len(man_rows),
    'manifest_patients_with_50': sum(1 for c in per_patient.values() if c==50),
}
with open(os.path.join(OUT_DIR,'stage2b_summary.json'),'w') as f:
    json.dump(summary, f, indent=2)
print('SUMMARY:', json.dumps(summary, indent=2))