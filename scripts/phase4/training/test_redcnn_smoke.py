"""
RED-CNN Smoke Test — Technical Validation Only
No real-patient data. Synthetic tensors only.
"""

import os
import sys
import tempfile
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from scripts.phase4.models.redcnn import REDCNN, count_parameters


def main():
    PASS = []
    FAIL = []

    def check(name, condition, detail=""):
        if condition:
            PASS.append(name)
            print(f"  PASS: {name}" + (f" ({detail})" if detail else ""))
        else:
            FAIL.append(name)
            print(f"  FAIL: {name}" + (f" ({detail})" if detail else ""))

    print("=" * 60)
    print("RED-CNN Smoke Test")
    print("=" * 60)

    # 1. Model construction
    print("\n1. Model construction")
    model = REDCNN(in_channels=1, out_channels=1, base_filters=64)
    n_params = count_parameters(model)
    check("Model instantiates", model is not None)
    check("Parameter count > 0", n_params > 0, f"{n_params:,} params")
    print(f"  Parameter count: {n_params:,}")

    # 2. Forward pass shape
    print("\n2. Forward pass (batch=2, 128x128)")
    x = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        y = model(x)
    check("Output shape matches input", y.shape == x.shape, str(y.shape))
    check("Output finite", torch.isfinite(y).all().item())
    check("Output in [-1,1]", (y >= -1.0).all().item() and (y <= 1.0).all().item(),
          f"[{y.min().item():.4f}, {y.max().item():.4f}]")

    # 3. Forward pass 512x512
    print("\n3. Forward pass (batch=1, 512x512)")
    x512 = torch.randn(1, 1, 512, 512)
    with torch.no_grad():
        y512 = model(x512)
    check("512x512 output shape", y512.shape == x512.shape, str(y512.shape))
    check("512x512 output finite", torch.isfinite(y512).all().item())

    # 4. Backward pass and gradients
    print("\n4. Backward pass")
    model.train()
    x_grad = torch.randn(2, 1, 128, 128, requires_grad=False)
    target = torch.randn(2, 1, 128, 128).clamp(-1, 1)
    pred = model(x_grad)
    loss = nn.L1Loss()(pred, target)
    loss.backward()
    grads_exist = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    check("Loss finite", torch.isfinite(loss).item(), f"loss={loss.item():.6f}")
    check("Gradients exist and finite", grads_exist)
    check("Loss backward works", True)

    # 5. Checkpoint save/load round trip
    print("\n5. Checkpoint round trip")
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        ckpt_path = tmp.name
    try:
        torch.save({"model_state_dict": model.state_dict(), "epoch": 1}, ckpt_path)
        model2 = REDCNN(in_channels=1, out_channels=1, base_filters=64)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model2.load_state_dict(ckpt["model_state_dict"])
        x_test = torch.randn(1, 1, 128, 128)
        with torch.no_grad():
            y1 = model(x_test)
            y2 = model2(x_test)
        check("Checkpoint load succeeds", True)
        check("Outputs match after reload", torch.allclose(y1, y2, atol=1e-6))
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)

    # 6. GPU memory feasibility
    print("\n6. GPU memory (GTX 1060 6GB)")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        model_gpu = REDCNN(in_channels=1, out_channels=1, base_filters=64).to(device)
        x_gpu = torch.randn(4, 1, 128, 128, device=device)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            y_gpu = model_gpu(x_gpu)
        peak_mem = torch.cuda.max_memory_allocated() / (1024**3)
        check("GPU forward pass works", y_gpu is not None)
        check("Peak GPU memory < 6GB", peak_mem < 6.0, f"{peak_mem:.2f} GB")
        print(f"  Peak GPU memory (batch=4, 128x128): {peak_mem:.2f} GB")
        torch.cuda.reset_peak_memory_stats()
        x_gpu2 = torch.randn(16, 1, 128, 128, device=device)
        with torch.no_grad():
            y_gpu2 = model_gpu(x_gpu2)
        peak_mem2 = torch.cuda.max_memory_allocated() / (1024**3)
        check("Batch=16 fits in 6GB", peak_mem2 < 6.0, f"{peak_mem2:.2f} GB")
        print(f"  Peak GPU memory (batch=16, 128x128): {peak_mem2:.2f} GB")
        del model_gpu, x_gpu, y_gpu, x_gpu2, y_gpu2
        torch.cuda.empty_cache()
    else:
        print("  SKIP: No CUDA available")

    # 7. Determinism
    print("\n7. Determinism")
    torch.manual_seed(123)
    m1 = REDCNN(in_channels=1, out_channels=1, base_filters=64)
    torch.manual_seed(123)
    m2 = REDCNN(in_channels=1, out_channels=1, base_filters=64)
    x_det = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        y_det1 = m1(x_det)
        y_det2 = m2(x_det)
    check("Deterministic init + forward", torch.allclose(y_det1, y_det2, atol=1e-6))

    # 8. Synthetic smoke test (tiny training step)
    print("\n8. Synthetic training step")
    model_smoke = REDCNN(in_channels=1, out_channels=1, base_filters=64)
    opt = torch.optim.Adam(model_smoke.parameters(), lr=1e-4)
    x_syn = torch.randn(4, 1, 128, 128).clamp(-1, 1)
    t_syn = torch.randn(4, 1, 128, 128).clamp(-1, 1)
    pred = model_smoke(x_syn)
    loss = nn.L1Loss()(pred, t_syn)
    opt.zero_grad()
    loss.backward()
    opt.step()
    check("Synthetic train step completes", True, f"loss={loss.item():.6f}")
    check("Loss finite after step", torch.isfinite(loss).item())

    # Summary
    print("\n" + "=" * 60)
    print(f"RESULTS: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
    else:
        print("ALL TESTS PASSED")
    print("=" * 60)
    assert not FAIL, f"Failed checks: {FAIL}"


if __name__ == "__main__":
    main()
