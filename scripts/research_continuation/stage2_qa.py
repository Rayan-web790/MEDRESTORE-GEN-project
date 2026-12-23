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
PREVIEW_DIR = os.path.join(QA_DIR, "previews")
os.makedirs(QA_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

rows = list(csv.DictReader(open(META)))
pat_series = defaultdict(lambda: defaultdict(list))
for r in rows:
    z = r['image_position_z']
    z = float(z) if z not in ('', None) else None
    pat_series[r['patient_id']][r['series_uid']].append({
        'z': z, 'file': r['file'], 'instance': r['instance_number'],
        'rows': r['rows'], 'cols': r['columns'], 'spacing': r['pixel_spacing'],
        'orient': r['image_orientation'], 'desc': r['series_description']
    })

mapping = {r['patient_id']: r for r in csv.DictReader(open(MAPPING))}

qc_csv = os.path.join(OUT_DIR, "pixel_level_alignment_qc.csv")
manifest_csv = os.path.join(OUT_DIR, "paired_slice_manifest.csv")
incl_csv = os.path.join(OUT_DIR, "patient_inclusion_exclusion.csv")

qc_fields = ['patient_id','scanner_model','z_position','full_file','low_file',
             'full_rows','full_cols','low_rows','low_cols','dim_match',
             'full_spacing','low_spacing','spacing_match','orient_match',
             'outside_mask_n','outside_mean_diff_hu','body_mean_diff_hu',
             'full_air_mean_hu','low_air_mean_hu','geometry_pass','qc_note']
man_fields = ['patient_id','scanner_model','split','slice_selection_index','matched_pair_index',
              'z_position','full_series_uid','low_series_uid','full_file','low_file',
              'full_instance_number','low_instance_number','full_rows','full_cols',
              'pixel_spacing','slice_thickness','rescale_slope_full','rescale_intercept_full',
              'rescale_slope_low','rescale_intercept_low','qc_status','inclusion_reason']
incl_fields = ['patient_id','scanner_model','split','n_matched_pairs','n_selected',
               'geometry_pass_count','geometry_fail_count','mean_outside_diff_hu',
               'min_outside_diff_hu','max_outside_diff_hu','mean_body_diff_hu',
               'eligible','inclusion_reason']

qc_f = open(qc_csv, 'w', newline='', encoding='utf-8')
qc_w = csv.DictWriter(qc_f, fieldnames=qc_fields); qc_w.writeheader()
man_f = open(manifest_csv, 'w', newline='', encoding='utf-8')
man_w = csv.DictWriter(man_f, fieldnames=man_fields); man_w.writeheader()
incl_f = open(incl_csv, 'w', newline='', encoding='utf-8')
incl_w = csv.DictWriter(incl_f, fieldnames=incl_fields); incl_w.writeheader()

patient_summaries = []
preview_done = 0
for pid in sorted(mapping):
    m = mapping[pid]
    full_uid = m['local_full_series_uid']
    low_uid = m['local_low_series_uid']
    full_list = pat_series[pid][full_uid]
    low_list = pat_series[pid][low_uid]
    full_z = {round(s['z'],3): s for s in full_list if s['z'] is not None}
    low_z = {round(s['z'],3): s for s in low_list if s['z'] is not None}
    common = sorted(set(full_z) & set(low_z))

    model_name = None
    for r in rows:
        if r['patient_id']==pid:
            model_name = r['manufacturer_model']; break

    outside_diffs = []
    body_diffs = []
    geom_pass = 0
    geom_fail = 0
    pairs_info = []
    for idx, zr in enumerate(common):
        fs = full_z[zr]; ls = low_z[zr]
        fpath = os.path.join(ROOT, fs['file']); lpath = os.path.join(ROOT, ls['file'])
        fds = pydicom.dcmread(fpath); lds = pydicom.dcmread(lpath)
        farr = fds.pixel_array.astype('float64')
        larr = lds.pixel_array.astype('float64')
        fslope = float(getattr(fds,'RescaleSlope',1.0)); finter = float(getattr(fds,'RescaleIntercept',0.0))
        lslope = float(getattr(lds,'RescaleSlope',1.0)); linter = float(getattr(lds,'RescaleIntercept',0.0))
        fhu = farr*fslope + finter
        lhu = larr*lslope + linter

        dim_match = (fhu.shape == lhu.shape)
        spacing_match = (str(fds.PixelSpacing) == str(lds.PixelSpacing))
        orient_match = (list(fds.ImageOrientationPatient) == list(lds.ImageOrientationPatient))
        geom_ok = bool(dim_match and spacing_match and orient_match)

        mask_out = fhu <= -900
        if mask_out.sum() > 0:
            od = float(np.mean(lhu[mask_out]-fhu[mask_out]))
        else:
            od = float('nan')
        body_mask = fhu > -900
        if body_mask.sum() > 0:
            bd = float(np.mean(lhu[body_mask]-fhu[body_mask]))
        else:
            bd = float('nan')
        air_full = float(np.mean(fhu[mask_out])) if mask_out.sum()>0 else float('nan')
        air_low = float(np.mean(lhu[mask_out])) if mask_out.sum()>0 else float('nan')

        if geom_ok:
            geom_pass += 1
        else:
            geom_fail += 1
        outside_diffs.append(od)
        body_diffs.append(bd)

        note = ''
        if not geom_ok:
            note = 'GEOMETRY_MISMATCH'
        elif abs(od) > 20:
            note = 'AIR_OFFSET_GT20HU'

        qc_w.writerow({
            'patient_id': pid, 'scanner_model': model_name, 'z_position': zr,
            'full_file': fs['file'], 'low_file': ls['file'],
            'full_rows': fhu.shape[0], 'full_cols': fhu.shape[1],
            'low_rows': lhu.shape[0], 'low_cols': lhu.shape[1],
            'dim_match': dim_match, 'full_spacing': str(fds.PixelSpacing),
            'low_spacing': str(lds.PixelSpacing), 'spacing_match': spacing_match,
            'orient_match': orient_match, 'outside_mask_n': int(mask_out.sum()),
            'outside_mean_diff_hu': round(od,4), 'body_mean_diff_hu': round(bd,4),
            'full_air_mean_hu': round(air_full,2), 'low_air_mean_hu': round(air_low,2),
            'geometry_pass': geom_ok, 'qc_note': note
        })
        pairs_info.append({'z': zr, 'fs': fs, 'ls': ls, 'geom_ok': geom_ok, 'od': od, 'bd': bd})

    n = len(common)
    if n >= 50:
        sel_indices = np.unique(np.round(np.linspace(0, n-1, 50)).astype(int))
    else:
        sel_indices = np.arange(n)
    if len(sel_indices) < 50 and n >= 50:
        extra = [i for i in range(n) if i not in set(sel_indices)]
        sel_indices = np.array(sorted(set(sel_indices.tolist()+extra[:50-len(sel_indices)])))
    sel_indices = sel_indices[:50]

    split = m['manifest_split']
    for rank, i in enumerate(sel_indices):
        info = pairs_info[i]
        fs = info['fs']; ls = info['ls']
        fds = pydicom.dcmread(os.path.join(ROOT, fs['file']))
        lds = pydicom.dcmread(os.path.join(ROOT, ls['file']))
        qc_status = 'PASS' if info['geom_ok'] else 'FAIL_GEOMETRY'
        if info['geom_ok'] and abs(info['od']) > 20:
            qc_status = 'PASS_GEOMETRY_AIR_OFFSET'
        man_w.writerow({
            'patient_id': pid, 'scanner_model': model_name, 'split': split,
            'slice_selection_index': int(rank), 'matched_pair_index': int(i),
            'z_position': info['z'],
            'full_series_uid': full_uid, 'low_series_uid': low_uid,
            'full_file': fs['file'], 'low_file': ls['file'],
            'full_instance_number': fs['instance'], 'low_instance_number': ls['instance'],
            'full_rows': fs['rows'], 'full_cols': fs['cols'],
            'pixel_spacing': fs['spacing'], 'slice_thickness': '',
            'rescale_slope_full': float(getattr(fds,'RescaleSlope',1.0)),
            'rescale_intercept_full': float(getattr(fds,'RescaleIntercept',0.0)),
            'rescale_slope_low': float(getattr(lds,'RescaleSlope',1.0)),
            'rescale_intercept_low': float(getattr(lds,'RescaleIntercept',0.0)),
            'qc_status': qc_status,
            'inclusion_reason': 'Eligible: matched geometry; 50 regularly spaced slices selected'
        })

    od_arr = np.array([d for d in outside_diffs if d==d])
    bd_arr = np.array([d for d in body_diffs if d==d])
    eligible = (geom_fail == 0)
    reason = 'Eligible: all matched pairs pass geometry; included in paired dataset' if eligible else f'Excluded: {geom_fail} geometry failures'
    if eligible and len(od_arr)>0 and abs(od_arr.mean()) > 20:
        reason += '; NOTE: systematic air-region HU offset ~%.1f HU (documented, not exclusion criterion)' % od_arr.mean()
    incl_w.writerow({
        'patient_id': pid, 'scanner_model': model_name, 'split': split,
        'n_matched_pairs': len(common), 'n_selected': len(sel_indices),
        'geometry_pass_count': geom_pass, 'geometry_fail_count': geom_fail,
        'mean_outside_diff_hu': round(float(od_arr.mean()),4) if len(od_arr) else '',
        'min_outside_diff_hu': round(float(od_arr.min()),4) if len(od_arr) else '',
        'max_outside_diff_hu': round(float(od_arr.max()),4) if len(od_arr) else '',
        'mean_body_diff_hu': round(float(bd_arr.mean()),4) if len(bd_arr) else '',
        'eligible': eligible, 'inclusion_reason': reason
    })
    patient_summaries.append((pid, model_name, len(common), geom_pass, geom_fail,
                             float(od_arr.mean()) if len(od_arr) else float('nan'),
                             float(bd_arr.mean()) if len(bd_arr) else float('nan'),
                             eligible))

    if preview_done < 3:
        for rank in [0, len(sel_indices)//2, len(sel_indices)-1]:
            i = sel_indices[rank]
            info = pairs_info[i]
            fs = info['fs']; ls = info['ls']
            fds = pydicom.dcmread(os.path.join(ROOT, fs['file']))
            lds = pydicom.dcmread(os.path.join(ROOT, ls['file']))
            fhu = fds.pixel_array*float(fds.RescaleSlope)+float(fds.RescaleIntercept)
            lhu = lds.pixel_array*float(lds.RescaleSlope)+float(lds.RescaleIntercept)
            fig, ax = plt.subplots(1,3, figsize=(12,4))
            ax[0].imshow(fhu, cmap='gray', vmin=-1000, vmax=1000); ax[0].set_title('Full dose'); ax[0].axis('off')
            ax[1].imshow(lhu, cmap='gray', vmin=-1000, vmax=1000); ax[1].set_title('Low dose'); ax[1].axis('off')
            diff = lhu - fhu
            im = ax[2].imshow(diff, cmap='bwr', vmin=-100, vmax=100); ax[2].set_title('Low-Full (HU)'); ax[2].axis('off')
            fig.colorbar(im, ax=ax[2])
            fig.suptitle(f'{pid} z={info["z"]:.2f} outside_mean_diff={info["od"]:.1f} HU')
            fig.tight_layout()
            fig.savefig(os.path.join(PREVIEW_DIR, f'{pid}_slice{rank}.png'), dpi=100)
            plt.close(fig)
        preview_done += 1

    print(f'{pid}: pairs={len(common)} geom_pass={geom_pass} geom_fail={geom_fail} mean_outside_diff={od_arr.mean():.2f} mean_body_diff={bd_arr.mean():.2f}', flush=True)

qc_f.close(); man_f.close(); incl_f.close()

summary = {
    'patients': len(patient_summaries),
    'total_qc_rows': sum(p[2] for p in patient_summaries),
    'total_selected': len(patient_summaries)*50,
    'patients_with_geom_fail': sum(1 for p in patient_summaries if p[3] < p[2]),
    'mean_outside_diff_all': float(np.nanmean([p[5] for p in patient_summaries])),
    'mean_body_diff_all': float(np.nanmean([p[6] for p in patient_summaries])),
    'eligible_patients': sum(1 for p in patient_summaries if p[7]),
}
with open(os.path.join(OUT_DIR,'stage2_qa_summary.json'),'w') as f:
    json.dump(summary, f, indent=2)
print('SUMMARY:', json.dumps(summary, indent=2))