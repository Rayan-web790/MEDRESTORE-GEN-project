"""Dry-run: verify training script components initialize correctly."""
import argparse
import os
import sys
import torch

sys.path.insert(0, os.path.abspath("."))
from scripts.phase4.models.variants import ModelA_ConditionalDDPM


def main():
    parser = argparse.ArgumentParser(description="Dry-run verification of Model A initialization and step.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic tensors instead of loading local dataset")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {device} ({dev_name})")

    # Model
    model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {params:,}")
    assert params == 8276993, f"Expected 8,276,993 got {params}"

    # Data
    if args.synthetic:
        batch = {
            "full": torch.randn(2, 1, 128, 128).clamp(-1, 1),
            "noisy": torch.randn(2, 1, 128, 128).clamp(-1, 1),
            "dose_fraction": torch.tensor([0.1, 0.25], dtype=torch.float32),
        }
    else:
        from scripts.phase4.data.dataset import MultiDoseCTDataset
        from torch.utils.data import DataLoader

        ds = MultiDoseCTDataset(split="train", patch_size=128, seed=42)
        dl = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, drop_last=True)
        batch = next(iter(dl))

    print(f"Batch full: {batch['full'].shape}, noisy: {batch['noisy'].shape}")
    print(f"Dose fractions: {batch['dose_fraction'].tolist()}")

    # Forward + backward
    x_full = batch["full"].to(device)
    y = batch["noisy"].to(device)
    d = batch["dose_fraction"].to(device)
    loss = model.forward_loss(x_full, y, d)
    loss_scaled = loss / 8.0
    loss_scaled.backward()
    print(f"Loss: {loss.item():.6f}, Scaled: {loss_scaled.item():.6f}")
    if torch.cuda.is_available():
        vram = torch.cuda.memory_reserved(device) / (1024**2)
        print(f"VRAM reserved: {vram:.0f} MB")

    # Optimizer step
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad()
    print(f"Grad norm: {float(grad_norm):.4f}")
    print("DRY RUN PASSED")


if __name__ == "__main__":
    main()
