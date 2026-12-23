"""Phase 4.18 E2 — Model A air-class collapse diagnosis.

Validation-only. Loads frozen restoration checkpoints, runs DDIM-50 inference on
the 100 validation slices, and reports, per arm and per patient, the air-region
(HU <= -900) bias, clipping mass, and HU-band-stratified error. No test data,
no training, no parameter tuning.
"""
import os, sys, json, torch, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.data.dataset import MultiDoseCTDataset, norm_to_hu
from scripts.phase4.evaluation.model_adapters import (
    load_restoration_model, run_restoration_model, NLMAdapter,
)

OUT_DIR = "logs/phase4/phase4_18"
os.makedirs(OUT_DIR, exist_ok=True)

ARMS = ["A", "B", "C_lambda_0.05", "C_lambda_0.10", "P2", "NLM"]

def hu_bands(f_hu):
    return {
        "air": f_hu <= -900.0,
        "lowatt": (f_hu > -900.0) & (f_hu <= -200.0),
        "soft": (f_hu > -200.0) & (f_hu <= 200.0),
        "bone": f_hu > 200.0,
    }

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=100)
    args = ap.parse_args()

    val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)
    n = len(val_ds)
    lo, hi = max(0, args.start), min(n, args.end)
    print(f"Validation slices: {n}; processing [{lo},{hi})", flush=True)
    device = torch.device("cuda:0")
    assert torch.cuda.is_available()

    # Preload models. A/C0.05/C0.10/P2 come from the frozen registry (hash-verified).
    # Model B is NOT in RESTORATION_CHECKPOINTS, so it is loaded directly from its
    # training checkpoint exactly as evaluate_model_b_full_validation.py does.
    models = {}
    for name in ["A", "C_lambda_0.05", "C_lambda_0.10", "P2"]:
        m, dev = load_restoration_model(name, device="cuda:0")
        models[name] = (m, dev)

    from scripts.phase4.models.variants import ModelB_ConditionalResidualDDPM
    import hashlib
    ck_b = "checkpoints/phase4/model_b/best_checkpoint.pt"
    with open(ck_b, "rb") as fh:
        h_b = hashlib.sha256(fh.read()).hexdigest()
    payload_b = torch.load(ck_b, map_location="cpu", weights_only=False)
    model_b = ModelB_ConditionalResidualDDPM(base_ch=64, time_dim=128, num_timesteps=1000)
    model_b.load_state_dict(payload_b["model_state_dict"], strict=True)
    model_b = model_b.to(device).eval()
    models["B"] = (model_b, device)
    with open(os.path.join(OUT_DIR, "e2_model_b_checkpoint.json"), "w") as fh:
        json.dump({"path": ck_b, "sha256": h_b,
                   "in_frozen_registry": False,
                   "note": "Model B is absent from RESTORATION_CHECKPOINTS; loaded from training best_checkpoint.pt"}, fh, indent=2)
    nlm = NLMAdapter()

    records = []
    for i in range(lo, hi):
        item = val_ds[i]
        pid = item["patient_id"]
        dose = item["dose_condition"]
        df = float(item["dose_fraction"])
        f_t = item["full"]          # (1,512,512)
        n_t = item["noisy"]
        d_t = item["dose_fraction"]

        f_np = f_t.squeeze().cpu().numpy()
        n_np = n_t.squeeze().cpu().numpy()
        f_hu = norm_to_hu(torch.from_numpy(f_np)).numpy()
        n_hu = norm_to_hu(torch.from_numpy(n_np)).numpy()
        bands = hu_bands(f_hu)

        for arm in ARMS:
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

            rec = {
                "patient_id": pid,
                "dose_condition": dose,
                "dose_fraction": df,
                "slice_idx": i,
                "arm": arm,
                "out_min_norm": float(restored.min()),
                "out_max_norm": float(restored.max()),
                "out_mean_norm": float(restored.mean()),
                "frac_at_minus1": float((restored <= -0.9999).mean()),
                "frac_at_plus1": float((restored >= 0.9999).mean()),
            }
            for bname, mask in bands.items():
                if mask.sum() == 0:
                    rec[f"mae_{bname}_hu"] = float("nan")
                    rec[f"bias_{bname}_hu"] = float("nan")
                    rec[f"n_{bname}"] = 0
                    continue
                diff = p_hu - f_hu
                rec[f"mae_{bname}_hu"] = float(np.mean(np.abs(diff[mask])))
                rec[f"bias_{bname}_hu"] = float(np.mean(diff[mask]))
                rec[f"n_{bname}"] = int(mask.sum())
                # degraded input baseline for the same band
                rec[f"mae_input_{bname}_hu"] = float(np.mean(np.abs(n_hu - f_hu)[mask]))
            # global
            rec["mae_global_hu"] = float(np.mean(np.abs(p_hu - f_hu)))
            rec["mae_input_global_hu"] = float(np.mean(np.abs(n_hu - f_hu)))
            records.append(rec)

            if (i + 1) % 10 == 0:
                print(f"  [{arm}] slice {i+1}/{n}", flush=True)

    df = pd.DataFrame(records)
    part_path = os.path.join(OUT_DIR, f"e2_per_slice_part_{lo:03d}_{hi:03d}.csv")
    df.to_csv(part_path, index=False)
    print(f"Wrote {part_path} ({len(df)} rows)", flush=True)
    print("DONE batch", flush=True)
    print(df.groupby("arm")[["mae_air_hu", "bias_air_hu", "frac_at_minus1"]].mean().to_string())


def aggregate():
    import glob
    parts = sorted(glob.glob(os.path.join(OUT_DIR, "e2_per_slice_part_*.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates(subset=["patient_id", "dose_condition", "slice_idx", "arm"])
    df.to_csv(os.path.join(OUT_DIR, "e2_per_slice.csv"), index=False)
    # aggregate
    agg = df.groupby("arm").agg(
        out_min_norm=("out_min_norm", "min"),
        out_max_norm=("out_max_norm", "max"),
        out_mean_norm=("out_mean_norm", "mean"),
        frac_at_minus1=("frac_at_minus1", "mean"),
        frac_at_plus1=("frac_at_plus1", "mean"),
        mae_air=("mae_air_hu", "mean"),
        bias_air=("bias_air_hu", "mean"),
        mae_lowatt=("mae_lowatt_hu", "mean"),
        bias_lowatt=("bias_lowatt_hu", "mean"),
        mae_soft=("mae_soft_hu", "mean"),
        bias_soft=("bias_soft_hu", "mean"),
        mae_bone=("mae_bone_hu", "mean"),
        bias_bone=("bias_bone_hu", "mean"),
        mae_global=("mae_global_hu", "mean"),
    ).reset_index()
    agg.to_csv(os.path.join(OUT_DIR, "e2_arm_summary.csv"), index=False)
    # per-patient air bias
    pp = df.groupby(["patient_id", "arm"]).agg(
        bias_air=("bias_air_hu", "mean"),
        mae_air=("mae_air_hu", "mean"),
        n_air=("n_air", "sum"),
    ).reset_index()
    pp.to_csv(os.path.join(OUT_DIR, "e2_per_patient_air.csv"), index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    import sys as _sys
    if "--aggregate" in _sys.argv:
        aggregate()
    else:
        main()
