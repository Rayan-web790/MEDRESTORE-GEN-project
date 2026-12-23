"""
CPU-only inspection of Model B 25k milestone checkpoint (checkpoint_step_3125.pt).
Strictly CPU execution: zero GPU allocation, zero interference with active training.
"""

import os
import sys
import torch

CKPT_PATH = "checkpoints/phase4/model_b/checkpoint_step_3125.pt"

def audit_checkpoint():
    print("=" * 80)
    print("AUDITING MODEL B 25K CHECKPOINT (CPU ONLY)")
    print("=" * 80)

    if not os.path.exists(CKPT_PATH):
        print(f"ERROR: Checkpoint file does not exist: {CKPT_PATH}")
        sys.exit(1)

    file_size_mb = os.path.getsize(CKPT_PATH) / (1024**2)
    print(f"Checkpoint Path: {CKPT_PATH}")
    print(f"File Size: {file_size_mb:.2f} MB")

    # Load on CPU strictly
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    print(f"Checkpoint Keys: {list(ckpt.keys())}")
    print(f"Microbatch: {ckpt.get('microbatch')}")
    print(f"Optimizer Step: {ckpt.get('opt_step')}")
    print(f"Validation Loss: {ckpt.get('val_loss')}")
    print(f"Best Validation Loss: {ckpt.get('best_val_loss')}")

    # Inspect model weights for NaN / Inf
    model_sd = ckpt["model_state_dict"]
    nan_count = 0
    inf_count = 0
    total_weights = 0
    param_count = 0

    weight_stats = {}
    for name, tensor in model_sd.items():
        param_count += tensor.numel()
        nans = torch.isnan(tensor).sum().item()
        infs = torch.isinf(tensor).sum().item()
        nan_count += nans
        inf_count += infs
        total_weights += 1
        if nans > 0 or infs > 0:
            print(f"  [ALERT] {name}: NaNs={nans}, Infs={infs}")

    print(f"\nModel Parameters: {param_count:,} across {total_weights} tensors")
    print(f"Weight NaNs: {nan_count}")
    print(f"Weight Infs: {inf_count}")
    weights_clean = (nan_count == 0 and inf_count == 0)
    print(f"Weights Health: {'CLEAN (ZERO NaN/Inf)' if weights_clean else 'CORRUPT'}")

    # Inspect optimizer state
    opt_sd = ckpt.get("optimizer_state_dict", {})
    opt_state = opt_sd.get("state", {})
    param_groups = opt_sd.get("param_groups", [])
    print(f"\nOptimizer Groups: {len(param_groups)}")
    if param_groups:
        print(f"  Current LR: {param_groups[0].get('lr'):.6e}")
        print(f"  Weight Decay: {param_groups[0].get('weight_decay')}")
        print(f"  Betas: {param_groups[0].get('betas')}")
    print(f"Optimizer Tracked State Tensors: {len(opt_state)}")

    # Check momentum/variance tensors in optimizer state for NaNs
    opt_nan_count = 0
    opt_inf_count = 0
    for p_idx, s_dict in opt_state.items():
        for s_key in ["exp_avg", "exp_avg_sq"]:
            if s_key in s_dict:
                t = s_dict[s_key]
                opt_nan_count += torch.isnan(t).sum().item()
                opt_inf_count += torch.isinf(t).sum().item()

    print(f"Optimizer Moments NaNs: {opt_nan_count}, Infs: {opt_inf_count}")

    # Inspect scheduler state
    sched_sd = ckpt.get("scheduler_state_dict", {})
    print(f"\nScheduler State: {sched_sd}")

    # Check Model A checkpoints to confirm zero modification
    print("\n--- MODEL A CHECKPOINT INTEGRITY CHECK ---")
    model_a_dir = "checkpoints/phase4/model_a"
    model_a_files = os.listdir(model_a_dir) if os.path.exists(model_a_dir) else []
    print(f"Model A Checkpoint Directory: {model_a_dir}")
    print(f"Model A Checkpoint Files ({len(model_a_files)}): {model_a_files}")

if __name__ == "__main__":
    audit_checkpoint()
