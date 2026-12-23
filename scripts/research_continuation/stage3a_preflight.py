import csv, os, json, random, hashlib
from collections import Counter, defaultdict

ROOT = os.environ.get("MEDRESTORE_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
STAGE2D1 = os.path.join(ROOT, "reports/research_continuation/stage2d1")
STAGE2C = os.path.join(ROOT, "reports/research_continuation/stage2c")
OUT_DIR = os.path.join(ROOT, "reports/research_continuation/stage3a")
os.makedirs(OUT_DIR, exist_ok=True)

# Load provenance data (Stage 2D.1 is authoritative)
recon = {r['patient_id']: r for r in csv.DictReader(open(os.path.join(STAGE2D1, 'provenance_classification_reconciliation.csv')))}
prov = {r['patient_id']: r for r in csv.DictReader(open(os.path.join(ROOT, "reports/research_continuation/provenance_verification.csv")))}
mapping = {r['patient_id']: r for r in csv.DictReader(open(os.path.join(ROOT, "reports/research_continuation/existing_patient_mapping.csv")))}
align = {r['patient_id']: r for r in csv.DictReader(open(os.path.join(ROOT, "reports/research_continuation/patient_level_alignment_summary.csv")))}
split_df = {r['patient_id']: r for r in csv.DictReader(open(os.path.join(ROOT, "datasets/manifests/patient_split.csv")))}

local_patients = sorted(mapping.keys())
flash_patients = [p for p in local_patients if prov[p]['manufacturer_model_name'] == 'Somatom Definition Flash']
asplus_patients = [p for p in local_patients if prov[p]['manufacturer_model_name'] == 'SOMATOM Definition AS+']

# ============================================================
# 1. cv_data_integrity_audit.csv
# ============================================================
audit_fields = ['patient_id', 'scanner_model', 'full_dose_series_available', 'low_dose_series_available',
    'study_uid_consistent', 'full_series_uid_consistent', 'low_series_uid_consistent',
    'slice_count_match', 'geometry_consistent', 'n_paired_slices', 'provenance_status',
    'integrity_status', 'notes']
audit_f = open(os.path.join(OUT_DIR, 'cv_data_integrity_audit.csv'), 'w', newline='', encoding='utf-8')
audit_w = csv.DictWriter(audit_f, fieldnames=audit_fields)
audit_w.writeheader()

all_ok = True
for pid in local_patients:
    m = mapping[pid]
    a = align[pid]
    p = prov[pid]
    r = recon[pid]
    
    full_ok = m['local_full_series_uid'] == m['manifest_full_series_uid'] and m['full_series_uid_match'] == 'True'
    low_ok = m['local_low_series_uid'] == m['manifest_low_series_uid'] and m['low_series_uid_match'] == 'True'
    study_ok = m['local_full_series_uid'].startswith('1.2.840')
    full_uid_consistent = m['full_series_uid_match'] == 'True'
    low_uid_consistent = m['low_series_uid_match'] == 'True'
    slice_match = (int(m['full_slice_count']) == int(m['low_slice_count']) == int(m['pairable_by_z_count']))
    geo_ok = m['geometry_match'] == 'True' and m['orientation_match'] == 'True' and m['pixel_spacing_match'] == 'True'
    n_slices = int(m['pairable_by_z_count'])
    prov_status = r['reconciliation_decision']
    
    issues = []
    if not full_ok: issues.append('full series mismatch')
    if not low_ok: issues.append('low series mismatch')
    if not full_uid_consistent: issues.append('full UID inconsistent')
    if not low_uid_consistent: issues.append('low UID inconsistent')
    if not slice_match: issues.append('slice count mismatch')
    if not geo_ok: issues.append('geometry mismatch')
    if prov_status != 'TCIA_MATCH_CONFIRMED': issues.append('provenance not confirmed')
    
    integrity = 'PASS' if len(issues) == 0 else 'FAIL: ' + '; '.join(issues)
    if len(issues) > 0: all_ok = False
    
    audit_w.writerow({
        'patient_id': pid,
        'scanner_model': p['manufacturer_model_name'],
        'full_dose_series_available': 'Yes' if full_ok else 'No',
        'low_dose_series_available': 'Yes' if low_ok else 'No',
        'study_uid_consistent': 'Yes' if study_ok else 'No',
        'full_series_uid_consistent': 'Yes' if full_uid_consistent else 'No',
        'low_series_uid_consistent': 'Yes' if low_uid_consistent else 'No',
        'slice_count_match': 'Yes' if slice_match else 'No',
        'geometry_consistent': 'Yes' if geo_ok else 'No',
        'n_paired_slices': n_slices,
        'provenance_status': prov_status,
        'integrity_status': integrity,
        'notes': '; '.join(issues) if issues else 'All checks passed'
    })

audit_f.close()
print(f"Created cv_data_integrity_audit.csv (all pass: {all_ok})")

# ============================================================
# 2. existing_checkpoint_patient_provenance.csv
# ============================================================
ckpt_fields = ['checkpoint_id', 'checkpoint_path', 'patients_used_train', 'patients_used_val',
    'patients_used_test', 'n_train_patients', 'n_val_patients', 'n_test_patients',
    'can_reuse_without_leakage', 'leakage_risk', 'notes']
ckpt_f = open(os.path.join(OUT_DIR, 'existing_checkpoint_patient_provenance.csv'), 'w', newline='', encoding='utf-8')
ckpt_w = csv.DictWriter(ckpt_f, fieldnames=ckpt_fields)
ckpt_w.writeheader()

# Original split: 39 train, 5 val, 5 test
train_patients = [p for p in local_patients if split_df[p]['split'] == 'train']
val_patients = [p for p in local_patients if split_df[p]['split'] == 'val']
test_patients = [p for p in local_patients if split_df[p]['split'] == 'test']

ckpt_entries = [
    ('baseline_p2', 'checkpoints/phase4/baseline_p2/checkpoint_step_12500.pt', train_patients, val_patients, test_patients),
    ('p2_sobel_lambda_0.05', 'checkpoints/phase4/p2_sobel_lambda_0.05/checkpoint_step_12500.pt', train_patients, val_patients, test_patients),
    ('p2_sobel_lambda_0.05_run2', 'checkpoints/phase4/p2_sobel_lambda_0.05_run2/checkpoint_step_12500.pt', train_patients, val_patients, test_patients),
]

for cid, cpath, tr, va, te in ckpt_entries:
    ckpt_w.writerow({
        'checkpoint_id': cid,
        'checkpoint_path': cpath,
        'patients_used_train': ';'.join(sorted(tr)),
        'patients_used_val': ';'.join(sorted(va)),
        'patients_used_test': ';'.join(sorted(te)),
        'n_train_patients': len(tr),
        'n_val_patients': len(va),
        'n_test_patients': len(te),
        'can_reuse_without_leakage': 'No',
        'leakage_risk': 'High - all 49 patients may appear in training or validation; held-out CV test patients were likely in train/val',
        'notes': 'Fold-specific retraining required. Checkpoint trained on original 39/5/5 split. Any CV fold whose test set overlaps with the original train/val sets would leak.'
    })

ckpt_f.close()
print("Created existing_checkpoint_patient_provenance.csv")

# ============================================================
# 3. five_fold_patient_assignments.csv
# ============================================================
# Stratified 5-fold: separate Flash and AS+ patients, shuffle with seed 42, assign round-robin
random.seed(42)
flash_shuffled = sorted(flash_patients)
random.shuffle(flash_shuffled)
asplus_shuffled = sorted(asplus_patients)
random.shuffle(asplus_shuffled)

n_folds = 5
fold_assignments = {p: None for p in local_patients}

# Assign Flash patients to folds round-robin
for i, p in enumerate(flash_shuffled):
    fold_assignments[p] = (i % n_folds) + 1

# Assign AS+ patients to folds round-robin
for i, p in enumerate(asplus_shuffled):
    fold_assignments[p] = (i % n_folds) + 1

# Count per fold
fold_counts = Counter(fold_assignments.values())
fold_flash = Counter()
fold_asplus = Counter()
for p in local_patients:
    if p in flash_patients:
        fold_flash[fold_assignments[p]] += 1
    else:
        fold_asplus[fold_assignments[p]] += 1

print("Fold counts:", dict(fold_counts))
print("Fold flash:", dict(fold_flash))
print("Fold asplus:", dict(fold_asplus))

# For each fold, determine train/val/test roles
# Test = held-out fold patients
# Dev = all other patients
# Val = ~5 patients from dev (deterministic: first 5 by sorted patient ID within dev, stratified)
# Train = dev minus val

assignments = []
for pid in local_patients:
    fold_id = fold_assignments[pid]
    scanner = prov[pid]['manufacturer_model_name']
    model_type = 'Flash' if pid in flash_patients else 'AS+'
    original_split = split_df[pid]['split']
    n_slices = int(mapping[pid]['pairable_by_z_count'])
    
    # Determine role will be set per-fold below; placeholder
    assignments.append({
        'patient_id': pid,
        'scanner_model': scanner,
        'model_type': model_type,
        'n_paired_slices': n_slices,
        'original_split': original_split,
        'fold_id': fold_id,
    })

# Now determine per-fold train/val/test
# For each fold, test = patients in that fold
# val = 5 patients from remaining (stratified: pick from Flash and AS+ proportionally)
# train = rest

fold_details = {}
for f in range(1, n_folds + 1):
    test_pids = [p for p in local_patients if fold_assignments[p] == f]
    dev_pids = [p for p in local_patients if fold_assignments[p] != f]
    
    # Stratified val selection: ~11% of dev, min 1 Flash + rest AS+
    dev_flash = sorted([p for p in dev_pids if p in flash_patients])
    dev_asplus = sorted([p for p in dev_pids if p in asplus_patients])
    
    n_val = 5
    n_val_flash = max(1, round(n_val * len(dev_flash) / len(dev_pids)))
    n_val_asplus = n_val - n_val_flash
    
    random.seed(42 + f)
    val_flash = random.sample(dev_flash, min(n_val_flash, len(dev_flash)))
    val_asplus = random.sample(dev_asplus, min(n_val_asplus, len(dev_asplus)))
    val_pids = sorted(val_flash + val_asplus)
    train_pids = sorted([p for p in dev_pids if p not in val_pids])
    
    fold_details[f] = {
        'test': sorted(test_pids),
        'val': val_pids,
        'train': train_pids,
    }

# Write five_fold_patient_assignments.csv
fold_fields = ['patient_id', 'scanner_model', 'model_type', 'n_paired_slices', 'original_split',
    'fold_id', 'fold_role', 'test_fold', 'val_fold', 'notes']
fold_f = open(os.path.join(OUT_DIR, 'five_fold_patient_assignments.csv'), 'w', newline='', encoding='utf-8')
fold_w = csv.DictWriter(fold_f, fieldnames=fold_fields)
fold_w.writeheader()

for a in assignments:
    pid = a['patient_id']
    fid = a['fold_id']
    # Determine role: test if in this fold, val if in val set of any fold, train otherwise
    role = 'test'  # default
    for f in range(1, n_folds + 1):
        if pid in fold_details[f]['test']:
            role = 'test'
            break
        elif pid in fold_details[f]['val']:
            role = 'validation'
        # else train (but check all folds first for test)
    # Re-check: if patient is test in their own fold
    if pid in fold_details[fid]['test']:
        role = 'test'
    elif pid in fold_details[fid]['val']:
        role = 'validation'
    else:
        role = 'train'
    
    fold_w.writerow({
        'patient_id': pid,
        'scanner_model': a['scanner_model'],
        'model_type': a['model_type'],
        'n_paired_slices': a['n_paired_slices'],
        'original_split': a['original_split'],
        'fold_id': fid,
        'fold_role': role,
        'test_fold': fid if role == 'test' else '',
        'val_fold': fid if role == 'validation' else '',
        'notes': f"Held-out test in fold {fid}" if role == 'test' else (f"Validation in fold {fid}" if role == 'validation' else f"Training in fold {fid}")
    })

fold_f.close()
print("Created five_fold_patient_assignments.csv")

# Save fold details for protocol
with open(os.path.join(OUT_DIR, 'fold_details.json'), 'w') as f:
    json.dump({str(k): v for k, v in fold_details.items()}, f, indent=2)

# Print fold summary
for f in range(1, n_folds + 1):
    d = fold_details[f]
    test_flash = sum(1 for p in d['test'] if p in flash_patients)
    test_as = sum(1 for p in d['test'] if p in asplus_patients)
    val_flash = sum(1 for p in d['val'] if p in flash_patients)
    val_as = sum(1 for p in d['val'] if p in asplus_patients)
    print(f"Fold {f}: test={len(d['test'])} (F={test_flash}, A={test_as}), val={len(d['val'])} (F={val_flash}, A={val_as}), train={len(d['train'])}")

print("ALL SCRIPT STEPS DONE")
