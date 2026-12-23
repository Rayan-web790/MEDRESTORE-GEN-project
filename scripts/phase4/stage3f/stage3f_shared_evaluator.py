"""Stage 3F: shared full-image evaluation framework.

All four model arms (NLM, P2, P2+Sobel, RED-CNN) are evaluated on identical
full-image spatial support. Patch-based models must reconstruct a full image
before metrics are computed. HU conversion follows the frozen protocol:
  hu = ((norm + 1) / 2) * (hu_max - hu_min) + hu_min,  hu_min=-1000, hu_max=1500.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import numpy as np

# Frozen protocol constants (configs/phase4/frozen_evaluation_protocol.json)
HU_MIN = -1000.0
HU_MAX = 1500.0
DATA_RANGE = 2.0
BODY_MASK_THRESHOLD = -900.0
PAD_VALUE = -1024.0


def norm_to_hu(norm: np.ndarray) -> np.ndarray:
    """Convert normalized [-1,1] image to HU using frozen protocol mapping."""
    return ((norm.astype(np.float64) + 1.0) / 2.0) * (HU_MAX - HU_MIN) + HU_MIN


def hu_to_norm(hu: np.ndarray) -> np.ndarray:
    return 2.0 * ((hu.astype(np.float64) - HU_MIN) / (HU_MAX - HU_MIN)) - 1.0


def make_hu_converter(slope: float = 1.0, intercept: float = -1024.0,
                      norm_range: Tuple[float, float] = (-1.0, 1.0),
                      hu_range: Tuple[float, float] = (HU_MIN, HU_MAX)) -> Callable[[np.ndarray], np.ndarray]:
    """Return a HU converter. Linear map from norm_range to hu_range.

    Defaults follow the frozen protocol (hu_range=(-1000,1500)).
    """
    lo_n, hi_n = norm_range
    lo_h, hi_h = hu_range
    scale = (hi_h - lo_h) / (hi_n - lo_n)

    def convert(x: np.ndarray) -> np.ndarray:
        return (x - lo_n) * scale + lo_h

    return convert


def body_mask(hu: np.ndarray, threshold: float = BODY_MASK_THRESHOLD) -> np.ndarray:
    """Body mask: full-dose HU > threshold."""
    return hu > threshold


def valid_pixel_mask(hu: np.ndarray, pad_value: float = PAD_VALUE) -> np.ndarray:
    """Pixels that are not padding (HU != pad_value) and finite."""
    return (hu != pad_value) & np.isfinite(hu)


def compute_l1(pred: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean absolute error on the given mask (or all pixels if None)."""
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {ref.shape}")
    diff = np.abs(pred.astype(np.float64) - ref.astype(np.float64))
    if mask is None:
        return float(np.mean(diff))
    if mask.shape != pred.shape:
        raise ValueError(f"Mask shape mismatch: {mask.shape} vs {pred.shape}")
    if not mask.any():
        raise ValueError("Mask has no True pixels")
    return float(np.mean(diff[mask]))


def compute_mae_hu(pred_hu: np.ndarray, ref_hu: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    return compute_l1(pred_hu, ref_hu, mask)


def compute_psnr(pred: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None,
                 data_range: float = DATA_RANGE) -> float:
    """PSNR in dB. data_range is the range of the (normalized) data (default 2.0 for [-1,1])."""
    if pred.shape != ref.shape:
        raise ValueError("Shape mismatch")
    diff = (pred.astype(np.float64) - ref.astype(np.float64))
    if mask is not None:
        if mask.shape != pred.shape:
            raise ValueError("Mask shape mismatch")
        if not mask.any():
            raise ValueError("Mask has no True pixels")
        mse = float(np.mean(diff[mask] ** 2))
    else:
        mse = float(np.mean(diff ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((data_range ** 2) / mse)


def compute_ssim(pred: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None,
                 data_range: float = DATA_RANGE) -> float:
    """SSIM over full slice (or masked region replaced) using skimage, data_range=2.0."""
    from skimage.metrics import structural_similarity as skimage_ssim
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if p.ndim == 3 and p.shape[0] == 1:
        p = p.squeeze(0)
    if r.ndim == 3 and r.shape[0] == 1:
        r = r.squeeze(0)
    if p.shape != r.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {r.shape}")
    if mask is None:
        return float(skimage_ssim(r, p, data_range=data_range))
    m = np.asarray(mask)
    if m.ndim == 3 and m.shape[0] == 1:
        m = m.squeeze(0)
    if m.shape != p.shape:
        raise ValueError(f"Mask shape mismatch: {m.shape} vs {p.shape}")
    # ssim_bgfilled: non-body pixels replaced by reference background value
    p_filled = p.copy()
    r_filled = r.copy()
    p_filled[~m] = r[~m]
    r_filled[~m] = r[~m]
    return float(skimage_ssim(r_filled, p_filled, data_range=data_range))


def compute_ssim_bgfilled(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray,
                          data_range: float = DATA_RANGE) -> float:
    """SSIM on full slice with non-mask pixels replaced by reference value."""
    return compute_ssim(pred, ref, mask=mask, data_range=data_range)


def reconstruct_from_patches(patches: np.ndarray, positions: List[Tuple[int, int]],
                            full_shape: Tuple[int, int], patch_size: int,
                            stride: Optional[int] = None) -> np.ndarray:
    """Assemble patches into a full image by averaging overlaps."""
    if patches.ndim == 4:
        patches = patches[:, 0, :, :]
    H, W = full_shape
    ph, pw = patches.shape[1], patches.shape[2]
    acc = np.zeros((H, W), dtype=np.float64)
    cnt = np.zeros((H, W), dtype=np.float64)
    for p, (y, x) in zip(patches, positions):
        acc[y:y + ph, x:x + pw] += p
        cnt[y:y + ph, x:x + pw] += 1.0
    cnt[cnt == 0] = 1.0
    out = (acc / cnt)
    return out.astype(patches.dtype)


def sliding_window_positions(H: int, W: int, patch_size: int, stride: int) -> List[Tuple[int, int]]:
    """Top-left positions for a sliding window with overlap; covers the full image."""
    if patch_size > H or patch_size > W:
        raise ValueError("patch_size larger than image")
    if stride <= 0:
        raise ValueError("stride must be positive")
    ys = list(range(0, H - patch_size + 1, stride))
    xs = list(range(0, W - patch_size + 1, stride))
    if not ys or ys[-1] != H - patch_size:
        ys.append(H - patch_size)
    if not xs or xs[-1] != W - patch_size:
        xs.append(W - patch_size)
    # dedupe
    ys = sorted(set(ys))
    xs = sorted(set(xs))
    return [(y, x) for y in ys for x in xs]


def evaluate_full_image(model_fn: Callable[[np.ndarray], np.ndarray],
                       ref: np.ndarray, inp: np.ndarray,
                       mask: Optional[np.ndarray] = None,
                       dose_condition: str = "unknown") -> dict:
    """Evaluate a model on one full image. model_fn takes input array, returns prediction array."""
    pred = model_fn(inp)
    if pred.shape != ref.shape:
        raise ValueError(f"Prediction shape {pred.shape} != reference {ref.shape}")
    l1 = compute_l1(pred, ref, mask)
    psnr = compute_psnr(pred, ref, mask)
    ssim = compute_ssim(pred, ref, mask=mask)
    return {
        "dose_condition": dose_condition,
        "shape": tuple(ref.shape),
        "l1": l1,
        "psnr": psnr,
        "ssim": ssim,
        "n_pixels": int(mask.sum()) if mask is not None else int(ref.size),
    }


def verify_identical_support(refs: List[np.ndarray], preds: List[np.ndarray]) -> None:
    """Raise if any reference/prediction shapes differ."""
    shapes = set(r.shape for r in refs) | set(p.shape for p in preds)
    if len(shapes) != 1:
        raise ValueError(f"Inconsistent spatial supports: {shapes}")


# ---------------- integrity checks ----------------

VALID_DOSE_CONDITIONS = {"sim_dose_10pct", "sim_dose_25pct", "real_low_dose_tcIA",
                         "real_low_dose", "unknown"}


def verify_no_role_overlap(patient_to_roles) -> None:
    """Raise if any patient has more than one role.

    Accepts either {patient: role} or {patient: [roles...]}.
    """
    from collections import defaultdict
    roles_by_patient = defaultdict(set)
    for pid, role in (patient_to_roles.items() if hasattr(patient_to_roles, "items") else []):
        if isinstance(role, str):
            roles_by_patient[pid].add(role)
        else:
            try:
                for r in role:
                    roles_by_patient[pid].add(r)
            except TypeError:
                roles_by_patient[pid].add(role)
    for pid, roles in roles_by_patient.items():
        if len(roles) != 1:
            raise ValueError(f"Patient {pid} has multiple roles: {roles}")


def verify_manifest_completeness(manifest_df, expected_patients: List[str],
                                expected_slices_per_patient: int = 50) -> None:
    """Raise if patients missing or slice counts wrong."""
    import pandas as pd
    df = manifest_df
    present = set(df["patient_id"].unique())
    missing = set(expected_patients) - present
    if missing:
        raise ValueError(f"Missing patients in manifest: {sorted(missing)}")
    counts = df.groupby("patient_id").size()
    bad = counts[counts != expected_slices_per_patient]
    if not bad.empty:
        raise ValueError(f"Patients without {expected_slices_per_patient} slices: {bad.to_dict()}")


def verify_dose_condition(dose_condition: str) -> None:
    if dose_condition not in VALID_DOSE_CONDITIONS:
        raise ValueError(f"Unexpected dose condition: {dose_condition}")


def verify_checkpoint_hash(path: str, expected_sha256: str) -> None:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Checkpoint hash mismatch for {path}: expected {expected_sha256}, got {actual}")


# ---------------- adapter interface ----------------

class ArmAdapter:
    """Base interface for a model arm. Subclasses implement predict()."""
    name: str = ""

    def predict(self, inp: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, inp: np.ndarray) -> np.ndarray:
        return self.predict(inp)


ARM_NAMES = ["NLM", "P2", "P2+Sobel", "RED-CNN"]
"""Canonical list of the four restoration arms."""