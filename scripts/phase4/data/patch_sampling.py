"""
MedRestore Gen — Phase 4.3: Body-Masked Patch Sampling
Module: scripts/phase4/data/patch_sampling.py

Extracts native-resolution 128x128 crops positioned within patient anatomical
tissue (body mask > -900 HU), avoiding empty background air regions.
"""

import numpy as np
import torch


def get_body_mask(image_norm: torch.Tensor, hu_threshold: float = -900.0) -> torch.Tensor:
    """
    Computes body mask from canonical normalized image in [-1, 1].
    -1000 HU -> -1.0, 1500 HU -> +1.0.
    HU = norm * 1250 + 250.
    norm_thresh = (hu_thresh - 250) / 1250.
    For -900 HU: norm_thresh = (-900 - 250) / 1250 = -1150 / 1250 = -0.92.
    """
    norm_thresh = (hu_threshold - 250.0) / 1250.0
    return image_norm > norm_thresh


def extract_body_patch(
    full_norm: torch.Tensor,
    noisy_norm: torch.Tensor,
    patch_size: int = 128,
    min_body_fraction: float = 0.35,
    rng: np.random.Generator = None
) -> tuple:
    """
    Extracts aligned (full, noisy) patches of size (patch_size, patch_size).
    Ensures the selected patch contains at least min_body_fraction anatomical tissue.
    
    Args:
        full_norm: Clean reference tensor of shape (1, H, W) or (H, W).
        noisy_norm: Degraded input tensor of shape (1, H, W) or (H, W).
        patch_size: Square patch dimension (128).
        min_body_fraction: Minimum percentage of voxels with HU > -900.
        rng: Optional numpy Generator for reproducibility.
    Returns:
        full_patch (1, 128, 128), noisy_patch (1, 128, 128)
    """
    if rng is None:
        rng = np.random.default_rng()

    if full_norm.ndim == 3:
        f_2d = full_norm.squeeze(0)
        n_2d = noisy_norm.squeeze(0)
    else:
        f_2d = full_norm
        n_2d = noisy_norm

    h, w = f_2d.shape
    body_mask = get_body_mask(f_2d, hu_threshold=-900.0).numpy()

    # Find valid row and column candidates containing body tissue
    row_sums = np.sum(body_mask, axis=1)
    col_sums = np.sum(body_mask, axis=0)

    valid_rows = np.where(row_sums > 0)[0]
    valid_cols = np.where(col_sums > 0)[0]

    if len(valid_rows) == 0 or len(valid_cols) == 0:
        # Fallback to center crop if mask is empty
        r = (h - patch_size) // 2
        c = (w - patch_size) // 2
    else:
        r_min = max(0, valid_rows[0] - patch_size // 4)
        r_max = min(h - patch_size, valid_rows[-1] - patch_size // 2)
        c_min = max(0, valid_cols[0] - patch_size // 4)
        c_max = min(w - patch_size, valid_cols[-1] - patch_size // 2)

        if r_min >= r_max:
            r_min, r_max = 0, h - patch_size
        if c_min >= c_max:
            c_min, c_max = 0, w - patch_size

        # Attempt up to 20 random samples to find a patch satisfying min_body_fraction
        best_r, best_c = (r_min + r_max) // 2, (c_min + c_max) // 2
        best_frac = 0.0

        for _ in range(20):
            r_cand = rng.integers(r_min, r_max + 1) if r_max > r_min else r_min
            c_cand = rng.integers(c_min, c_max + 1) if c_max > c_min else c_min

            patch_mask = body_mask[r_cand:r_cand + patch_size, c_cand:c_cand + patch_size]
            frac = np.mean(patch_mask)
            if frac > best_frac:
                best_frac = frac
                best_r, best_c = r_cand, c_cand
            if frac >= min_body_fraction:
                best_r, best_c = r_cand, c_cand
                break

        r, c = best_r, best_c

    f_patch = f_2d[r:r + patch_size, c:c + patch_size].unsqueeze(0).contiguous()
    n_patch = n_2d[r:r + patch_size, c:c + patch_size].unsqueeze(0).contiguous()
    return f_patch, n_patch
