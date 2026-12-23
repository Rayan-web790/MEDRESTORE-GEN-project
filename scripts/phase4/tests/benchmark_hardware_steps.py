"""
MedRestore Gen — Phase 4.3: Hardware & Computational Cost Verification
Script: scripts/phase4/tests/benchmark_hardware_steps.py

Measures exact physical GPU execution latencies on NVIDIA GeForce GTX 1060 6GB for:
1. One physical microbatch (B=2, 128x128 forward + backward)
2. Eight accumulated microbatches (K=8, effective batch size 16)
3. One optimizer update (AdamW step + zero_grad on 8.28M FP32 params)
4. One full-slice evaluation pass (512x512 full resolution)
5. One complete validation pass estimate (50 slices)
"""

import time
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import torch
import torch.nn as nn
from scripts.phase4.models.variants import (
    ModelC_ContourResidualDDPM,
    BaselineP2_DirectRegressionUNet
)

def run_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("PHASE 4.3 HARDWARE & COMPUTATIONAL COST BENCHMARK")
    print("=" * 80)
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})")
    
    # 1. Benchmark Physical Microbatch (B=2, 128x128)
    model = ModelC_ContourResidualDDPM(base_ch=64, time_dim=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    x_full = torch.randn(2, 1, 128, 128, device=device)
    y = torch.randn(2, 1, 128, 128, device=device)
    d = torch.tensor([0.10, 0.25], device=device)
    
    # Warmup
    for _ in range(5):
        loss, _, _ = model.forward_loss(x_full, y, d)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    
    # Measure 1 Physical Microbatch (Forward + Backward)
    torch.cuda.reset_peak_memory_stats(device)
    n_micro_iter = 50
    t0 = time.time()
    for _ in range(n_micro_iter):
        loss, _, _ = model.forward_loss(x_full, y, d)
        loss.backward()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    t_microbatch = (time.time() - t0) / n_micro_iter
    vram_alloc_micro = torch.cuda.max_memory_allocated(device) / (1024**2)
    vram_res_micro = torch.cuda.max_memory_reserved(device) / (1024**2)
    
    # Measure 1 Optimizer Step alone (AdamW step + zero_grad)
    loss, _, _ = model.forward_loss(x_full, y, d)
    loss.backward()
    torch.cuda.synchronize()
    
    n_opt_iter = 50
    t0 = time.time()
    for _ in range(n_opt_iter):
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    t_opt_update = (time.time() - t0) / n_opt_iter
    
    # Measure 8 Accumulated Microbatches + 1 Optimizer Step
    n_accum_iter = 10
    t0 = time.time()
    for _ in range(n_accum_iter):
        optimizer.zero_grad()
        for _ in range(8):
            loss, _, _ = model.forward_loss(x_full, y, d)
            (loss / 8.0).backward()
        optimizer.step()
    torch.cuda.synchronize()
    t_full_optimizer_cycle = (time.time() - t0) / n_accum_iter
    
    # Measure Full-Slice Evaluation (1 slice, 512x512)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()
    model.eval()
    y_full = torch.randn(1, 1, 512, 512, device=device)
    d_single = torch.tensor([0.25], device=device)
    
    # 1 slice forward pass (single evaluation)
    with torch.no_grad():
        t0 = time.time()
        for _ in range(10):
            # Model forward with fixed t and d
            t_test = torch.tensor([500], device=device)
            _ = model.unet(torch.cat([y_full, y_full], dim=1), t_test, d_single)
        torch.cuda.synchronize()
        t_eval_single_forward = (time.time() - t0) / 10
        vram_eval_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
        vram_eval_res = torch.cuda.max_memory_reserved(device) / (1024**2)
        
    # DDIM 50-step sampling for 1 full slice
    t0 = time.time()
    _ = model.restore(y_full, d_single, num_steps=50, use_ddim=True)
    torch.cuda.synchronize()
    t_ddim_50_slice = time.time() - t0
    
    # Direct Regression U-Net full-slice evaluation
    reg_model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128).to(device)
    reg_model.eval()
    with torch.no_grad():
        t0 = time.time()
        for _ in range(20):
            _ = reg_model.restore(y_full, d_single)
        torch.cuda.synchronize()
        t_reg_slice = (time.time() - t0) / 20
        
    print(f"\n1. Physical Microbatch (B=2, 128x128):")
    print(f"   - Latency (forward + backward): {t_microbatch*1000:.2f} ms")
    print(f"   - Peak VRAM Allocated:           {vram_alloc_micro:.2f} MB")
    print(f"   - Peak VRAM Reserved:            {vram_res_micro:.2f} MB")
    
    print(f"\n2. Optimizer Update (AdamW on 8.28M FP32 params):")
    print(f"   - Latency (step + zero_grad):    {t_opt_update*1000:.2f} ms")
    
    print(f"\n3. Full Accumulated Optimizer Cycle (8 Microbatches + 1 Update):")
    print(f"   - Total Latency (B_eff = 16):    {t_full_optimizer_cycle*1000:.2f} ms ({t_full_optimizer_cycle:.3f} s)")
    print(f"   - Theoretical sum (8*t_mb + t_opt): {(8*t_microbatch + t_opt_update)*1000:.2f} ms")
    
    print(f"\n4. Full 512x512 Evaluation Mode:")
    print(f"   - Single UNet Forward Pass:      {t_eval_single_forward*1000:.2f} ms")
    print(f"   - Direct Regression 1 Slice:     {t_reg_slice*1000:.2f} ms")
    print(f"   - DDIM 50-Step Sampling 1 Slice: {t_ddim_50_slice:.3f} s")
    print(f"   - Peak VRAM Allocated (Eval):    {vram_eval_alloc:.2f} MB")
    print(f"   - Peak VRAM Reserved (Eval):     {vram_eval_res:.2f} MB")
    
    # Estimates for complete training schedules
    # Schedule A: 100,000 Microbatches (12,500 Optimizer Steps)
    total_compute_sec_sched_a = 12500 * t_full_optimizer_cycle
    # 20 validation passes of 50 slices via DDIM 50
    val_overhead_sched_a = 20 * (50 * t_ddim_50_slice)
    
    print(f"\n5. Schedule A (100,000 Microbatches = 12,500 Optimizer Steps):")
    print(f"   - In-Memory Active GPU Compute:  {total_compute_sec_sched_a:.1f} s ({total_compute_sec_sched_a/60:.2f} min)")
    print(f"   - Validation Pass (50 slices x 20 checkpoints): {val_overhead_sched_a:.1f} s ({val_overhead_sched_a/60:.2f} min)")
    print(f"   - Total Estimated Compute + Val: {(total_compute_sec_sched_a + val_overhead_sched_a)/60:.2f} min")
    print("=" * 80)

if __name__ == "__main__":
    run_benchmark()
