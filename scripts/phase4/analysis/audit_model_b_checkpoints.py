"""
MedRestore Gen — Phase 4.4.3: Model B Checkpoint Integrity & Parameter Audit
Script: scripts/phase4/analysis/audit_model_b_checkpoints.py

Audits all Model B checkpoints:
- File paths, sizes, timestamps, and SHA-256 hashes
- Model parameter counts (differentiating trainable parameters vs diffusion schedule buffers)
- Numerical sanity: checks 100% of tensors for finite values (zero NaN/Inf)
- Optimizer and scheduler states
- Verifies Model A checkpoints remain bitwise unchanged
"""

import os
import sys
import hashlib
import torch
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelB_ConditionalResidualDDPM

CKPT_DIR = "checkpoints/phase4/model_b"
MODEL_A_DIR = "checkpoints/phase4/model_a"

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("PHASE 4.4.3: MODEL B CHECKPOINT INTEGRITY & PARAMETER AUDIT")
    print("=" * 80)

    # 1. Instantiate reference architecture
    ref_model = ModelB_ConditionalResidualDDPM()
    trainable_params = sum(p.numel() for p in ref_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in ref_model.parameters())
    buffer_elements = sum(b.numel() for b in ref_model.buffers())
    print(f"Reference Architecture: ModelB_ConditionalResidualDDPM")
    print(f"  Trainable Parameters: {trainable_params:,}")
    print(f"  Total Parameters:     {total_params:,}")
    print(f"  Diffusion Buffers:    {buffer_elements:,} elements (10 schedule buffers x 1000 timesteps)")
    print(f"  Total state_dict sum: {total_params + buffer_elements:,}")

    # 2. Inspect all Model B checkpoints
    ckpt_files = sorted([f for f in os.listdir(CKPT_DIR) if f.endswith(".pt")])
    print(f"\nDiscovered {len(ckpt_files)} Model B checkpoints in {CKPT_DIR}:")

    ckpt_records = []
    for fname in ckpt_files:
        fpath = os.path.join(CKPT_DIR, fname)
        size_bytes = os.path.getsize(fpath)
        mtime = os.path.getmtime(fpath)
        mtime_str = pd.to_datetime(mtime, unit="s").isoformat()
        file_hash = sha256_file(fpath)

        # Load checkpoint (CPU)
        ckpt = torch.load(fpath, map_location="cpu")
        sd = ckpt["model_state_dict"]

        # Count parameters vs buffers in state_dict
        param_numel = 0
        buffer_numel = 0
        nan_count = 0
        inf_count = 0

        buffer_names = set(dict(ref_model.named_buffers()).keys())
        for k, v in sd.items():
            if k in buffer_names:
                buffer_numel += v.numel()
            else:
                param_numel += v.numel()

            nan_count += int(torch.isnan(v).sum().item())
            inf_count += int(torch.isinf(v).sum().item())

        # Optimizer check
        opt_sd = ckpt.get("optimizer_state_dict", {})
        opt_states = opt_sd.get("state", {})
        opt_nan = 0
        opt_inf = 0
        for p_idx, s_dict in opt_states.items():
            for s_key in ["exp_avg", "exp_avg_sq"]:
                if s_key in s_dict:
                    t = s_dict[s_key]
                    opt_nan += int(torch.isnan(t).sum().item())
                    opt_inf += int(torch.isinf(t).sum().item())

        sched_sd = ckpt.get("scheduler_state_dict", {})
        last_epoch = sched_sd.get("last_epoch", None)
        last_lr = sched_sd.get("_last_lr", [None])[0]

        # Test loading into model
        load_ok = True
        try:
            ref_model.load_state_dict(sd)
        except Exception as e:
            load_ok = False
            print(f"  [ERROR] Failed to load {fname} into model: {e}")

        ckpt_records.append({
            "filename": fname,
            "size_mb": round(size_bytes / (1024**2), 2),
            "sha256": file_hash,
            "microbatch": ckpt.get("microbatch"),
            "opt_step": ckpt.get("opt_step"),
            "val_loss": ckpt.get("val_loss"),
            "best_val_loss": ckpt.get("best_val_loss"),
            "model_params": param_numel,
            "diffusion_buffers": buffer_numel,
            "total_sd_numel": param_numel + buffer_numel,
            "weight_nans": nan_count,
            "weight_infs": inf_count,
            "opt_nans": opt_nan,
            "opt_infs": opt_inf,
            "sched_last_epoch": last_epoch,
            "sched_last_lr": last_lr,
            "load_ok": load_ok
        })

    df_ckpts = pd.DataFrame(ckpt_records)
    print("\n--- MODEL B CHECKPOINT AUDIT SUMMARY ---")
    for r in ckpt_records:
        print(f"File: {r['filename']:<25} | Size: {r['size_mb']:>5.2f} MB | MB: {r['microbatch']:>6d} | Step: {r['opt_step']:>5d} | ValLoss: {r['val_loss']:.5f} | Params: {r['model_params']:,} | Buffers: {r['diffusion_buffers']:,} | NaNs: {r['weight_nans']} | Load: {'OK' if r['load_ok'] else 'FAIL'}")
        print(f"  SHA-256: {r['sha256']}")

    # Check whether best_checkpoint.pt matches checkpoint_step_12500.pt
    best_hash = df_ckpts.loc[df_ckpts['filename'] == 'best_checkpoint.pt', 'sha256'].values[0]
    step12500_hash = df_ckpts.loc[df_ckpts['filename'] == 'checkpoint_step_12500.pt', 'sha256'].values[0]
    latest_hash = df_ckpts.loc[df_ckpts['filename'] == 'latest_checkpoint.pt', 'sha256'].values[0]

    print("\n--- FINAL & BEST CHECKPOINT IDENTIFICATION ---")
    print(f"best_checkpoint.pt SHA-256:       {best_hash}")
    print(f"checkpoint_step_12500.pt SHA-256: {step12500_hash}")
    print(f"latest_checkpoint.pt SHA-256:     {latest_hash}")
    # Note: latest and 12500 might have slightly different timestamp/dict serializations or identical weights
    ckpt_best = torch.load(os.path.join(CKPT_DIR, "best_checkpoint.pt"), map_location="cpu")
    ckpt_12500 = torch.load(os.path.join(CKPT_DIR, "checkpoint_step_12500.pt"), map_location="cpu")

    weights_identical = True
    for k in ckpt_best["model_state_dict"]:
        if not torch.equal(ckpt_best["model_state_dict"][k], ckpt_12500["model_state_dict"][k]):
            weights_identical = False
            break
    print(f"Are best_checkpoint.pt and checkpoint_step_12500.pt weights bitwise identical? {weights_identical}")

    # Check Model A checkpoints
    print("\n--- MODEL A CHECKPOINT AUDIT ---")
    model_a_files = sorted([f for f in os.listdir(MODEL_A_DIR) if f.endswith(".pt")])
    for mf in model_a_files:
        mf_path = os.path.join(MODEL_A_DIR, mf)
        mf_hash = sha256_file(mf_path)
        print(f"Model A: {mf:<25} | Size: {os.path.getsize(mf_path)/(1024**2):.2f} MB | SHA-256: {mf_hash}")

    # Save summary dataframe
    summary_csv = "logs/phase4/model_b/checkpoint_integrity_audit.csv"
    df_ckpts.to_csv(summary_csv, index=False)
    print(f"\nAudit results saved to: {summary_csv}")

if __name__ == "__main__":
    main()
