import os
import sys
import torch

sys.path.insert(0, ".")
from scripts.phase4.models.variants import ModelA_ConditionalDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt_path = "checkpoints/phase4/model_a/checkpoint_step_9375.pt"
ckpt = torch.load(ckpt_path, map_location=device)
model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

diffusion = model.diffusion
val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)

# Check across multiple validation slices: <LOCAL_PATIENT_ID> (idx 0), <LOCAL_PATIENT_ID> (idx 20), <LOCAL_PATIENT_ID> (idx 40), <LOCAL_PATIENT_ID> (idx 60), <LOCAL_PATIENT_ID> (idx 80)
rep_indices = [0, 20, 40, 60, 80]
num_steps = 50

times = torch.linspace(0, diffusion.num_timesteps - 1, num_steps).long().to(device)
times_prev = torch.cat([torch.tensor([-1], device=device), times[:-1]])

print("=" * 80)
print("DIAGNOSTIC TRACE: 75k Checkpoint (checkpoint_step_9375.pt) DDIM Reverse Steps")
print("=" * 80)

for idx in rep_indices:
    item = val_ds[idx]
    y = item["noisy"].unsqueeze(0).to(device)
    d = item["dose_fraction"].unsqueeze(0).to(device)
    
    torch.manual_seed(42 + idx)
    x_t = torch.randn(1, 1, 512, 512, device=device)
    
    max_x0_overall = -float("inf")
    min_x0_overall = float("inf")
    has_nan_or_inf = False
    
    trace_steps = []
    
    for i in reversed(range(num_steps)):
        t_curr = torch.full((1,), times[i], device=device, dtype=torch.long)
        t_prev = times_prev[i].item()
        
        with torch.no_grad():
            inp = torch.cat([x_t, y], dim=1)
            eps_pred = model.unet(inp, t_curr, d)
            
            alpha_bar_curr = diffusion._extract(diffusion.alphas_cumprod, t_curr, x_t.shape)
            x_0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)
            
            if torch.isnan(x_0_pred).any() or torch.isinf(x_0_pred).any():
                has_nan_or_inf = True
                
            x0_min = x_0_pred.min().item()
            x0_max = x_0_pred.max().item()
            max_x0_overall = max(max_x0_overall, x0_max)
            min_x0_overall = min(min_x0_overall, x0_min)
            
            if t_prev >= 0:
                t_prev_t = torch.full((1,), int(t_prev), device=device, dtype=torch.long)
                alpha_bar_prev = diffusion._extract(diffusion.alphas_cumprod, t_prev_t, x_t.shape)
            else:
                alpha_bar_prev = torch.ones_like(alpha_bar_curr)
                
            dir_xt = torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            x_t = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt
            
        if i in [49, 45, 40, 30, 20, 10, 0]:
            trace_steps.append((i, times[i].item(), x0_min, x0_max, x_t.min().item(), x_t.max().item()))
            
    print(f"Patient {item['patient_id']} ({item['dose_condition']}): has_nan_inf={has_nan_or_inf}")
    print(f"  Global x0_pred range across all 50 steps: [{min_x0_overall:.2f}, {max_x0_overall:.2f}]")
    for step_i, t_val, x0_lo, x0_hi, xt_lo, xt_hi in trace_steps:
        print(f"    Step {step_i:2d} (t={t_val:3d}): x0_pred=[{x0_lo:6.2f}, {x0_hi:6.2f}] | x_t=[{xt_lo:6.2f}, {xt_hi:6.2f}]")

print("\nTrajectory check complete!")
