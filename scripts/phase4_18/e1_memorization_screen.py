"""Phase 4.18 E1 — Nearest-neighbor memorization screen (validation only).

Implements the E1 protocol from Phase 4.17 §8.
Supports --build-ref (build and save reference bank) and --start/--end (batch validation).
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.model_adapters import (
    load_restoration_model, run_restoration_model, NLMAdapter,
)

OUT_DIR = "logs/phase4/phase4_18"
os.makedirs(OUT_DIR, exist_ok=True)

HU_MIN, HU_MAX = -1000.0, 1500.0
N_BINS_HU = 64
N_BINS_GRAD = 48
N_FFT_BINS = 32
MS_SCALES = [3, 7, 15]
MS_DOWNSAMPLE = 32


def hu_histogram(hu_arr, n_bins=N_BINS_HU):
    hist, _ = np.histogram(hu_arr, bins=n_bins, range=(HU_MIN, HU_MAX))
    hist = hist.astype(np.float64)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def gradient_histogram(hu_arr, n_bins=N_BINS_GRAD):
    from scipy.ndimage import sobel
    gx = sobel(hu_arr, axis=0)
    gy = sobel(hu_arr, axis=1)
    mag = np.sqrt(gx**2 + gy**2)
    max_mag = np.percentile(mag, 99.9) if mag.size > 0 else 1.0
    if max_mag <= 0:
        max_mag = 1.0
    hist, _ = np.histogram(mag, bins=n_bins, range=(0, max_mag))
    hist = hist.astype(np.float64)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def multiscale_std(hu_arr, scales=MS_SCALES, downsample=MS_DOWNSAMPLE):
    from scipy.ndimage import uniform_filter
    blocks = []
    for sc in scales:
        mean = uniform_filter(hu_arr.astype(np.float64), size=sc)
        sq = uniform_filter(hu_arr.astype(np.float64)**2, size=sc)
        var = np.maximum(sq - mean**2, 0.0)
        std = np.sqrt(var)
        h, w = std.shape
        step_h = max(1, h // downsample)
        step_w = max(1, w // downsample)
        ds = std[::step_h, ::step_w]
        if ds.shape[0] < downsample or ds.shape[1] < downsample:
            ds = np.resize(ds, (downsample, downsample))
        else:
            ds = ds[:downsample, :downsample]
        blocks.append(ds.flatten())
    return np.concatenate(blocks)


def fft_power_spectrum(hu_arr, n_bins=N_FFT_BINS):
    f = np.fft.fft2(hu_arr.astype(np.float64))
    fshift = np.fft.fftshift(f)
    power = np.abs(fshift)**2
    h, w = power.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy)**2 + (X - cx)**2)
    max_r = np.sqrt(cy**2 + cx**2)
    bins = np.linspace(0, max_r, n_bins + 1)
    spectrum = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (r >= bins[i]) & (r < bins[i+1])
        if mask.sum() > 0:
            spectrum[i] = power[mask].mean()
    s = spectrum.sum()
    if s > 0:
        spectrum /= s
    return spectrum


def compute_descriptor(hu_arr):
    h = hu_histogram(hu_arr)
    g = gradient_histogram(hu_arr)
    m = multiscale_std(hu_arr)
    f = fft_power_spectrum(hu_arr)
    return np.concatenate([h, g, m, f])


def cosine_distance(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - np.dot(a, b) / (na * nb)


def build_reference_bank():
    print("Building reference bank...", flush=True)
    train_manifest = pd.read_csv("datasets/processed/phase4_multidose/dataset_manifest.csv")
    train_records = train_manifest[train_manifest["split"] == "train"].reset_index(drop=True)
    ref_records = train_records.drop_duplicates(subset=["full_sop_uid"]).reset_index(drop=True)
    print(f"Reference records: {len(ref_records)}", flush=True)

    shard_cache = {}
    R_descriptors = []
    R_patient_ids = []
    R_uids = []

    for i, row in ref_records.iterrows():
        shard_path = row["shard_path"]
        s_rank = int(row["tensor_slice_index"])
        if shard_path not in shard_cache:
            shard_cache[shard_path] = torch.load(shard_path, map_location="cpu", weights_only=False)
        shard_data = shard_cache[shard_path]
        full_slice = shard_data["full_dose_normalized"][s_rank].squeeze().cpu().numpy()
        f_hu = norm_to_hu(torch.from_numpy(full_slice)).numpy()
        desc = compute_descriptor(f_hu)
        R_descriptors.append(desc)
        R_patient_ids.append(row["patient_id"])
        R_uids.append(row["full_sop_uid"])
        if (i + 1) % 50 == 0:
            print(f"  Reference {i+1}/{len(ref_records)}", flush=True)

    R_desc = np.array(R_descriptors)
    R_patients = np.array(R_patient_ids)
    R_uids = np.array(R_uids)

    # Z-score
    R_mean = R_desc.mean(axis=0)
    R_std = R_desc.std(axis=0)
    R_std[R_std == 0] = 1.0
    R_desc_z = (R_desc - R_mean) / R_std

    np.save(os.path.join(OUT_DIR, "e1_R_desc_z.npy"), R_desc_z)
    np.save(os.path.join(OUT_DIR, "e1_R_patients.npy"), R_patients)
    np.save(os.path.join(OUT_DIR, "e1_R_uids.npy"), R_uids)
    np.save(os.path.join(OUT_DIR, "e1_R_mean.npy"), R_mean)
    np.save(os.path.join(OUT_DIR, "e1_R_std.npy"), R_std)
    print(f"Saved reference bank: {len(R_desc)} x {R_desc.shape[1]}", flush=True)
    return R_desc_z, R_patients, R_uids, R_mean, R_std


def load_reference_bank():
    R_desc_z = np.load(os.path.join(OUT_DIR, "e1_R_desc_z.npy"))
    R_patients = np.load(os.path.join(OUT_DIR, "e1_R_patients.npy"), allow_pickle=True)
    R_uids = np.load(os.path.join(OUT_DIR, "e1_R_uids.npy"), allow_pickle=True)
    R_mean = np.load(os.path.join(OUT_DIR, "e1_R_mean.npy"))
    R_std = np.load(os.path.join(OUT_DIR, "e1_R_std.npy"))
    return R_desc_z, R_patients, R_uids, R_mean, R_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="A")
    ap.add_argument("--build-ref", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=100)
    args = ap.parse_args()

    if args.build_ref:
        build_reference_bank()
        return

    arm = args.arm
    lo, hi = args.start, args.end
    print(f"E1: arm={arm}, slices [{lo},{hi})", flush=True)

    R_desc_z, R_patients, R_uids, R_mean, R_std = load_reference_bank()
    print(f"Loaded reference bank: {len(R_desc_z)} x {R_desc_z.shape[1]}", flush=True)

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    n = len(val_ds)
    lo = max(0, lo)
    hi = min(n, hi)
    print(f"Processing [{lo},{hi}) of {n}", flush=True)

    device = torch.device("cuda:0")
    assert torch.cuda.is_available()

    if arm == "B":
        from scripts.phase4.models.variants import ModelB_ConditionalResidualDDPM
        payload_b = torch.load("checkpoints/phase4/model_b/best_checkpoint.pt", map_location="cpu", weights_only=False)
        model = ModelB_ConditionalResidualDDPM(base_ch=64, time_dim=128, num_timesteps=1000)
        model.load_state_dict(payload_b["model_state_dict"], strict=True)
        model = model.to(device).eval()
        models = {arm: (model, device)}
    elif arm == "NLM":
        nlm = NLMAdapter()
        models = None
    else:
        m, dev = load_restoration_model(arm, device="cuda:0")
        models = {arm: (m, dev)}

    results = []
    t0 = time.time()
    for i in range(lo, hi):
        item = val_ds[i]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        df = float(item["dose_fraction"])
        f_t = item["full"]
        n_t = item["noisy"]
        d_t = item["dose_fraction"]

        f_np = f_t.squeeze().cpu().numpy()
        n_np = n_t.squeeze().cpu().numpy()
        f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
        n_hu = norm_to_hu(torch.from_numpy(n_np)).numpy()

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
        if arm == "NLM":
            restored = nlm.denoise(n_t).squeeze().cpu().numpy()
        else:
            m, dev = models[arm]
            out = run_restoration_model(arm, m, n_t, d_t, seed=42, device=dev, num_steps=50)
            restored = out.squeeze().cpu().numpy()
        p_hu = norm_to_hu(torch.from_numpy(restored)).numpy()

        desc_y = compute_descriptor(n_hu)
        desc_xhat = compute_descriptor(p_hu)
        desc_x = compute_descriptor(f_hu)

        desc_y_z = (desc_y - R_mean) / R_std
        desc_xhat_z = (desc_xhat - R_mean) / R_std
        desc_x_z = (desc_x - R_mean) / R_std

        def nn(q_desc):
            dists = np.array([cosine_distance(q_desc, r) for r in R_desc_z])
            order = np.argsort(dists)
            d1 = dists[order[0]]
            d2 = dists[order[1]] if len(dists) > 1 else d1
            margin = d2 / d1 if d1 > 0 else 1.0
            nn_idx = order[0]
            return d1, d2, margin, nn_idx, str(R_uids[nn_idx]), str(R_patients[nn_idx])

        d1_y, d2_y, m_y, _, uid_y, pat_y = nn(desc_y_z)
        d1_xhat, d2_xhat, m_xhat, _, uid_xhat, pat_xhat = nn(desc_xhat_z)
        d1_x, d2_x, m_x, _, uid_x, pat_x = nn(desc_x_z)

        delta = d1_xhat - d1_y

        results.append({
            "patient_id": pid,
            "dose_condition": dose,
            "slice_idx": i,
            "arm": arm,
            "d1_input": float(d1_y),
            "d1_output": float(d1_xhat),
            "d1_reference": float(d1_x),
            "margin_input": float(m_y),
            "margin_output": float(m_xhat),
            "nn_input_uid": uid_y,
            "nn_output_uid": uid_xhat,
            "nn_input_patient": pat_y,
            "nn_output_patient": pat_xhat,
            "nn_changed": int(uid_y != uid_xhat),
            "delta": float(delta),
            "delta_negative": int(delta < 0),
        })

        if (i + 1) % 10 == 0 or i == hi - 1:
            print(f"  Slice {i+1}/{n}", flush=True)

    df = pd.DataFrame(results)
    part_path = os.path.join(OUT_DIR, f"e1_{arm}_part_{lo:03d}_{hi:03d}.csv")
    df.to_csv(part_path, index=False)
    print(f"Wrote {part_path} ({len(df)} rows)", flush=True)
    print(df.groupby("arm")[["d1_input", "d1_output", "delta"]].mean().to_string() if "arm" in df.columns else df[["d1_input", "d1_output", "delta"]].mean().to_string())
    print("DONE batch", flush=True)


if __name__ == "__main__":
    main()
