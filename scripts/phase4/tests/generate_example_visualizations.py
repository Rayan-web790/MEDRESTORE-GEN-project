import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from scripts.phase4.models.variants import ModelA_ConditionalDDPM
from scripts.phase4.data.dataset import MultiDoseCTDataset
from scripts.phase4.tests.evaluate_full_validation_cohort import run_batched_ddim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_ds = MultiDoseCTDataset(split="val", patch_size=None, seed=42)

df = pd.read_csv("logs/phase4/model_a/full_validation_metrics.csv")
print(f"Loaded {len(df)} records from full_validation_metrics.csv")

df_75k = df[(df["checkpoint"].str.contains("75k")) & (df["mode_key"] == "unclipped")].copy()
best_row = df_75k.loc[df_75k["mae_body_hu"].idxmin()]
worst_row = df_75k.loc[df_75k["mae_body_hu"].idxmax()]

print(f"Best: Patient {best_row['patient_id']} Slice {best_row['slice_index']} ({best_row['dose_condition']}) MAE: {best_row['mae_body_hu']:.1f} HU")
print(f"Worst: Patient {worst_row['patient_id']} Slice {worst_row['slice_index']} ({worst_row['dose_condition']}) MAE: {worst_row['mae_body_hu']:.1f} HU")

ckpt_path = "checkpoints/phase4/model_a/checkpoint_step_9375.pt"
ckpt = torch.load(ckpt_path, map_location=device)
model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

def norm_to_hu(arr):
    return ((arr + 1.0) / 2.0) * 2500.0 - 1000.0

viz_dir = "reports/phase4_model_development/visualizations/model_a"
os.makedirs(viz_dir, exist_ok=True)

for case_label, row in [("best", best_row), ("worst", worst_row)]:
    item = val_ds[int(row["sample_idx"])]
    y_t = item["noisy"].unsqueeze(0).to(device)
    d_t = item["dose_fraction"].unsqueeze(0).to(device)
    f_np = item["full"].squeeze().numpy()
    n_np = item["noisy"].squeeze().numpy()

    torch.manual_seed(42 + int(row["sample_idx"]))
    with torch.no_grad():
        res_t = run_batched_ddim(model, y_t, d_t, mode="unclipped", batch_indices=[int(row["sample_idx"])], device=device)
    p_np = res_t.squeeze().numpy()

    f_img = norm_to_hu(f_np)
    n_img = norm_to_hu(n_np)
    p_img = norm_to_hu(p_np)
    err_img = np.abs(p_img - f_img)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    vmin, vmax = -1000.0, 1000.0

    axes[0].imshow(n_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Degraded Input ({row['dose_condition']})")
    axes[0].axis("off")

    axes[1].imshow(p_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("Model A Restored (75k)")
    axes[1].axis("off")

    axes[2].imshow(f_img, cmap="gray", vmin=vmin, vmax=vmax)
    axes[2].set_title("Full-Dose Reference")
    axes[2].axis("off")

    im3 = axes[3].imshow(err_img, cmap="hot", vmin=0.0, vmax=250.0)
    axes[3].set_title("Absolute Error (HU)")
    axes[3].axis("off")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    title = f"{case_label.upper()} RESTORATION: {row['patient_id']} (Slice {row['slice_index']}, {row['dose_condition']})\nBody PSNR: {row['psnr_body_db']:.2f} dB | Body MAE: {row['mae_body_hu']:.1f} HU | Contour MAE: {row['mae_contour_body']:.4f}"
    plt.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_p = os.path.join(viz_dir, f"full_val_{case_label}_restoration.png")
    plt.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved:", out_p)

print("Visualizations successfully saved!")
