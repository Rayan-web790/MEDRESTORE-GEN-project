"""
MedRestore Gen — Phase 4.3: Evaluation Metrics & Clinical Analysis Suite
Module: scripts/phase4/evaluation/metrics.py

Implements PSNR, SSIM, physical HU errors (global, body-masked, tissue-stratified),
anatomical contour errors, false-contour rate, and Monte Carlo uncertainty quantification.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim
from scripts.phase4.models.losses import SobelOperators


def norm_to_hu_np(norm_arr: np.ndarray, hu_min: float = -1000.0, hu_max: float = 1500.0) -> np.ndarray:
    """Converts normalized numpy array [-1.0, 1.0] to physical HU."""
    return ((norm_arr + 1.0) / 2.0) * (hu_max - hu_min) + hu_min


def compute_fidelity_metrics(pred_norm: np.ndarray, target_norm: np.ndarray, body_mask: np.ndarray = None) -> dict:
    """
    Computes PSNR and SSIM on normalized arrays in [-1.0, 1.0].
    """
    if pred_norm.ndim == 3 and pred_norm.shape[0] == 1:
        pred_norm = pred_norm.squeeze(0)
    if target_norm.ndim == 3 and target_norm.shape[0] == 1:
        target_norm = target_norm.squeeze(0)

    # Global metrics
    psnr_global = float(skimage_psnr(target_norm, pred_norm, data_range=2.0))
    ssim_global = float(skimage_ssim(target_norm, pred_norm, data_range=2.0))

    # Masked metrics
    if body_mask is not None:
        if body_mask.ndim == 3:
            body_mask = body_mask.squeeze(0)
        p_masked = pred_norm.copy()
        t_masked = target_norm.copy()
        p_masked[~body_mask] = -1.0
        t_masked[~body_mask] = -1.0
        psnr_body = float(skimage_psnr(t_masked, p_masked, data_range=2.0))
        ssim_body = float(skimage_ssim(t_masked, p_masked, data_range=2.0))
    else:
        psnr_body = psnr_global
        ssim_body = ssim_global

    return {
        "psnr_global_db": psnr_global,
        "ssim_global": ssim_global,
        "psnr_body_db": psnr_body,
        "ssim_body": ssim_body
    }


def compute_hu_metrics(pred_hu: np.ndarray, target_hu: np.ndarray, body_mask: np.ndarray = None) -> dict:
    """
    Computes global, body-masked, and tissue-stratified physical HU errors.
    """
    if pred_hu.ndim == 3:
        pred_hu = pred_hu.squeeze(0)
    if target_hu.ndim == 3:
        target_hu = target_hu.squeeze(0)

    diff = np.abs(pred_hu - target_hu)
    diff_sq = (pred_hu - target_hu) ** 2

    # Global
    mae_global = float(np.mean(diff))
    rmse_global = float(np.sqrt(np.mean(diff_sq)))

    # Body mask (> -900 HU)
    if body_mask is None:
        body_mask = target_hu > -900.0
    elif body_mask.ndim == 3:
        body_mask = body_mask.squeeze(0)

    if np.any(body_mask):
        mae_body = float(np.mean(diff[body_mask]))
        rmse_body = float(np.sqrt(np.mean(diff_sq[body_mask])))
    else:
        mae_body, rmse_body = mae_global, rmse_global

    # Tissue compartments
    mask_low = (target_hu < -700.0) & body_mask
    mask_inter = (target_hu >= -700.0) & (target_hu < -200.0) & body_mask
    mask_soft = (target_hu >= -200.0) & (target_hu <= 200.0) & body_mask
    mask_high = (target_hu > 200.0) & body_mask

    return {
        "mae_global_hu": mae_global,
        "rmse_global_hu": rmse_global,
        "mae_body_hu": mae_body,
        "rmse_body_hu": rmse_body,
        "mae_low_attenuation_hu": float(np.mean(diff[mask_low])) if np.any(mask_low) else 0.0,
        "mae_intermediate_hu": float(np.mean(diff[mask_inter])) if np.any(mask_inter) else 0.0,
        "mae_soft_tissue_hu": float(np.mean(diff[mask_soft])) if np.any(mask_soft) else 0.0,
        "mae_high_attenuation_hu": float(np.mean(diff[mask_high])) if np.any(mask_high) else 0.0,
    }


def compute_contour_metrics(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    tolerance_px: int = 2,
    edge_threshold: float = 0.15
) -> dict:
    """
    Computes anatomical contour error and false-contour rate.
    """
    if pred_norm.ndim == 2:
        pred_norm = pred_norm.unsqueeze(0).unsqueeze(0)
    elif pred_norm.ndim == 3:
        pred_norm = pred_norm.unsqueeze(0)

    if target_norm.ndim == 2:
        target_norm = target_norm.unsqueeze(0).unsqueeze(0)
    elif target_norm.ndim == 3:
        target_norm = target_norm.unsqueeze(0)

    sobel = SobelOperators().to(pred_norm.device)
    _, _, p_mag = sobel(pred_norm)
    _, _, t_mag = sobel(target_norm)

    # 1. Contour Mean Absolute Error
    mae_grad = float(torch.mean(torch.abs(p_mag - t_mag)).item())

    # 2. False-Contour Rate
    p_edge = (p_mag.squeeze().detach().cpu().numpy() > edge_threshold)
    t_edge = (t_mag.squeeze().detach().cpu().numpy() > edge_threshold)

    if not np.any(p_edge):
        fcr = 0.0
    else:
        # Distance transform to reference edges
        dist_to_true_edges = distance_transform_edt(~t_edge)
        # False edges: detected edges farther than tolerance_px from any true edge
        false_edges = p_edge & (dist_to_true_edges > tolerance_px)
        fcr = float(np.sum(false_edges) / np.sum(p_edge))

    return {
        "mae_gradient": mae_grad,
        "false_contour_rate": fcr
    }


def compute_uncertainty_maps(sample_list: list) -> tuple:
    """Pixel-wise mean and sample standard deviation over K stochastic samples.

    Terminology: this measures *stochastic sampling variability under
    initial-latent perturbation* when used with eta=0 DDIM. It is not a
    calibrated predictive uncertainty and not a validated prediction interval.

    Rules:
      * empty list -> ValueError;
      * shape mismatch -> ValueError;
      * non-finite sample -> ValueError;
      * K=1 -> std_map is all zeros (sample SD is undefined for one sample).
    """
    if not sample_list:
        raise ValueError("sample_list must contain at least one tensor")
    if not all(torch.is_tensor(s) for s in sample_list):
        raise TypeError("all samples must be torch tensors")
    shape = tuple(sample_list[0].shape)
    for i, s in enumerate(sample_list):
        if tuple(s.shape) != shape:
            raise ValueError("sample %d shape %s != %s" % (i, tuple(s.shape), shape))
        if not torch.isfinite(s).all():
            raise ValueError("sample %d contains non-finite values" % i)
    stacked = torch.stack(sample_list, dim=0)  # (K, 1, H, W)
    mean_map = torch.mean(stacked, dim=0)
    if stacked.shape[0] == 1:
        std_map = torch.zeros_like(mean_map)
    else:
        std_map = torch.std(stacked, dim=0, unbiased=True)
    return mean_map, std_map
