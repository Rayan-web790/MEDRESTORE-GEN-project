#!/usr/bin/env .venv/Scripts/python
# Fold 3 P2 evaluation on validation data only (test strictly held out)
import pandas as pd
import numpy as np
import torch
import pydicom
import os
import sys

sys.path.insert(0, '.')
from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet
from scripts.phase4.stage3f.stage3f_shared_evaluator import norm_to_hu, body_mask, compute_l1, compute_psnr, compute_ssim_bgfilled
from scripts.phase4.evaluation.metrics_corrected import corrected_restoration_metrics

# Load Fold 3 P2 best checkpoint
ckpt_path = 'experiments/cv_2026/fold_3/p2/best_checkpoint.pt'
payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False)
model.load_state_dict(payload['model_state_dict'], strict=True)
model = model.to('cuda:0').eval()

# Load val manifest - all validation patients (5 patients: <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>)
manifest = pd.read_csv('reports/research_continuation/stage3f/stage3f_50slice_manifest.csv')
val_df = manifest[manifest['fold_role'] == 'val']
print(f'All val patients: {val_df["patient_id"].unique().tolist()}')
print(f'All val slices: {len(val_df)}')

# Fold 3 in the 5-fold CV has these test patients (from five_fold_patient_assignments):
# <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>
# But the grant-authorized test patients are only: <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>
# We must keep test strictly held out, so evaluate on validation patients only

device = torch.device('cuda:0')
DOSE_FRACTION = 0.25
results = []

# Process ALL validation slices (5 patients, 50 slices each = 250 slices)
for _, r in val_df.iterrows():
    ref_path = r['reference_image_path'].replace('\\\\', '/')
    low_path = r['input_image_path'].replace('\\\\', '/')
    
    # Read reference DICOM
    ds = pydicom.dcmread(os.path.join('.', ref_path))
    stored = np.asarray(ds.pixel_array).astype(np.float32)
    slope = float(getattr(ds, 'RescaleSlope', 1.0) or 1.0)
    intercept = float(getattr(ds, 'RescaleIntercept', -1024.0))
    hu = stored * slope + intercept
    hu = np.clip(hu, -1000.0, 1500.0)
    norm = (2.0 * ((hu - (-1000.0)) / (1500.0 - (-1000.0))) - 1.0).astype(np.float32)
    
    # Read low-dose DICOM
    ds2 = pydicom.dcmread(os.path.join('.', low_path))
    stored2 = np.asarray(ds2.pixel_array).astype(np.float32)
    slope2 = float(getattr(ds2, 'RescaleSlope', 1.0) or 1.0)
    intercept2 = float(getattr(ds2, 'RescaleIntercept', -1024.0))
    hu2 = stored2 * slope2 + intercept2
    hu2 = np.clip(hu2, -1000.0, 1500.0)
    norm2 = (2.0 * ((hu2 - (-1000.0)) / (1500.0 - (-1000.0))) - 1.0).astype(np.float32)
    
    x = torch.from_numpy(norm2).unsqueeze(0).unsqueeze(0).float().to(device)
    d = torch.tensor(DOSE_FRACTION, dtype=torch.float32).to(device)
    with torch.no_grad():
        out = model.restore(x, d)
    
    pred = out.squeeze().cpu().numpy().astype(np.float32)
    ref_norm = norm
    
    bm = body_mask(norm_to_hu(ref_norm))
    l1_norm = compute_l1(pred, ref_norm, bm)
    psnr = compute_psnr(pred, ref_norm, bm)
    ssim_bg = compute_ssim_bgfilled(pred, ref_norm, bm)
    cm = corrected_restoration_metrics(pred, ref_norm, body_mask=bm)
    
    results.append({
        'patient_id': r['patient_id'],
        'slice_id': int(r['slice_id']),
        'l1_norm_body': float(l1_norm),
        'mae_body_hu': float(cm.get('mae_outside_body_hu', np.nan)),
        'psnr_body_db': float(psnr),
        'ssim_bgfilled': float(ssim_bg),
        'contour_mae_sobel': float(cm.get('contour_mae_sobel', np.nan)),
    })

df_results = pd.DataFrame(results)
print()
print('Fold 3 P2 validation on all val data (5 patients, 250 slices):')
if len(df_results) > 0:
    print(f'Processed {len(df_results)} slices')
    print(f'Mean L1 body: {df_results["l1_norm_body"].mean():.6f}')
    print(f'Mean MAE body: {df_results["mae_body_hu"].mean():.2f} HU')
    print(f'Mean PSNR: {df_results["psnr_body_db"].mean():.2f} dB')
    print(f'Mean SSIM: {df_results["ssim_bgfilled"].mean():.4f}')
else:
    print('No results - check patient matching')
    print(f'Val patient IDs in manifest: {val_df["patient_id"].unique().tolist()}')
    # Check which patients are in the checkpoint data
    print(f'Checkpoint was trained on Fold 3 data')

# Save results
df_results.to_csv('experiments/results_sprint_2026/fold3_p2_val_summary.csv', index=False)
print()
print('Saved: experiments/results_sprint_2026/fold3_p2_val_summary.csv')
