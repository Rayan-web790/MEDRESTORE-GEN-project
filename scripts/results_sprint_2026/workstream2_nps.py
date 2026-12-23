"""Workstream 2: Noise Power Spectrum (NPS) analysis."""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.phase4.models.variants import BaselineP2_DirectRegressionUNet
from scripts.phase4.stage3f.stage3f_shared_evaluator import norm_to_hu
import pydicom

MANIFEST = "reports/research_continuation/stage3f/stage3f_50slice_manifest.csv"
OUT_DIR = "experiments/results_sprint_2026/workstream2_nps"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("reports/results_sprint_2026", exist_ok=True)

TEST_PATIENTS = ["<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>"]
P2_CKPT = "experiments/cv_2026/fold_1/p2/checkpoint_step_3125.pt"
DOSE_FRACTION = 0.25
HU_MIN, HU_MAX = -1000.0, 1500.0
ROI = 128

def load_norm(rel):
    path = os.path.join(ROOT, rel.replace("\\","/"))
    ds = pydicom.dcmread(path)
    stored = np.asarray(ds.pixel_array)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", -1024.0))
    hu = stored.astype(np.float32)*np.float32(slope)+np.float32(intercept)
    hu = np.clip(hu, HU_MIN, HU_MAX)
    norm = (2.0*((hu-HU_MIN)/(HU_MAX-HU_MIN))-1.0).astype(np.float32)
    spacing = float(ds.PixelSpacing[0]) if hasattr(ds,"PixelSpacing") else 0.7421875
    return norm, spacing

def run_p2(ckpt, noisy):
    import torch
    device = torch.device("cuda:0")
    model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128, use_smooth_l1=False)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model = model.to(device).eval()
    x = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0).float().to(device)
    d = torch.tensor(DOSE_FRACTION, dtype=torch.float32).to(device)
    with torch.no_grad():
        out = model.restore(x, d)
    return out.squeeze().cpu().numpy().astype(np.float32)

df = pd.read_csv(MANIFEST)
df = df[df["patient_id"].isin(TEST_PATIENTS)]

# sample 5 slices per patient
sampled = []
for pid, g in df.groupby("patient_id"):
    gg = g.sort_values("slice_id").iloc[::max(1, len(g)//5)][:5]
    sampled.append(gg)
sampled = pd.concat(sampled).reset_index(drop=True)
print("N slices:", len(sampled))

def nps_radial(img, spacing):
    # central ROI
    h, w = img.shape
    cy, cx = h//2, w//2
    roi = img[cy-ROI//2:cy+ROI//2, cx-ROI//2:cx+ROI//2].astype(np.float64)
    roi = roi - roi.mean()
    # taper: Hann window to reduce spectral leakage
    wx = np.hanning(ROI); wy = np.hanning(ROI)
    window = np.outer(wy, wx)
    roi = roi * window
    F = np.fft.fft2(roi)
    F = np.fft.fftshift(F)
    power = (np.abs(F)**2) / (ROI*ROI)
    # radial bins
    fx = np.fft.fftfreq(ROI, d=spacing)
    fx = np.fft.fftshift(fx)
    fy = fx.copy()
    FX, FY = np.meshgrid(fx, fy)
    fr = np.sqrt(FX**2 + FY**2)
    # bin
    fmax = fr.max()
    bins = np.linspace(0, fmax, 65)
    centers = 0.5*(bins[1:]+bins[:-1])
    vals = np.zeros(len(centers))
    counts = np.zeros(len(centers))
    for i in range(len(centers)):
        m = (fr >= bins[i]) & (fr < bins[i+1])
        if m.any():
            vals[i] = power[m].mean()
            counts[i] = m.sum()
    return centers, vals

conditions = {"full_dose": [], "low_dose": [], "p2_restored": []}
freqs = None
for _, r in sampled.iterrows():
    full, sp = load_norm(r["reference_image_path"])
    low, _ = load_norm(r["input_image_path"])
    restored = run_p2(P2_CKPT, low)
    for name, img in [("full_dose", full), ("low_dose", low), ("p2_restored", restored)]:
        f, v = nps_radial(img, sp)
        conditions[name].append(v)
        if freqs is None:
            freqs = f

# aggregate
agg = {}
for name, vals in conditions.items():
    arr = np.array(vals)
    agg[name] = {
        "freq_cycles_per_mm": freqs,
        "mean_power": arr.mean(axis=0),
        "sd_power": arr.std(axis=0, ddof=1),
        "n": arr.shape[0],
    }

# save CSV
for name, a in agg.items():
    out_df = pd.DataFrame({
        "freq_cycles_per_mm": a["freq_cycles_per_mm"],
        "mean_power": a["mean_power"],
        "sd_power": a["sd_power"],
    })
    out_df.to_csv(os.path.join(OUT_DIR, f"nps_{name}.csv"), index=False)

# plot
fig, ax = plt.subplots(figsize=(8,5))
for name, color in [("full_dose","#1f4e79"),("low_dose","#8b2e2e"),("p2_restored","#2e7d32")]:
    a = agg[name]
    ax.plot(a["freq_cycles_per_mm"], a["mean_power"], label=name, color=color)
    ax.fill_between(a["freq_cycles_per_mm"], a["mean_power"]-a["sd_power"], a["mean_power"]+a["sd_power"], color=color, alpha=0.2)
ax.set_xlabel("Spatial frequency (cycles/mm)")
ax.set_ylabel("NPS (power)")
ax.set_title("Radial NPS: full-dose vs simulated low-dose vs P2 restored")
ax.legend()
ax.set_yscale("log")
fig.tight_layout()
fig.savefig(os.path.join("reports/results_sprint_2026", "nps_radial.png"), dpi=120)
plt.close(fig)

# quantitative summary: power in low/mid/high freq bands
summary = []
for name, a in agg.items():
    f = a["freq_cycles_per_mm"]; p = a["mean_power"]
    low_band = (f < 0.2)
    mid_band = (f >= 0.2) & (f < 0.5)
    high_band = (f >= 0.5)
    summary.append({
        "condition": name,
        "n_samples": a["n"],
        "power_low_freq_mean": float(np.mean(p[low_band])) if low_band.any() else float("nan"),
        "power_mid_freq_mean": float(np.mean(p[mid_band])) if mid_band.any() else float("nan"),
        "power_high_freq_mean": float(np.mean(p[high_band])) if high_band.any() else float("nan"),
    })
pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "nps_band_summary.csv"), index=False)
print(pd.DataFrame(summary).to_string(index=False))
print("NPS done")
