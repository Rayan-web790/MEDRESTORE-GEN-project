"""
MedRestore Gen - Phase 4.11.2 corrected restoration metrics.

This module is additive. It does not change the legacy ``compute_fidelity_metrics``
keys used by historical validation scripts. The corrected estimators are:

  * ``psnr_body_mse_db``   - MSE over body pixels only, data_range = 2.0
  * ``ssim_bgfilled``      - legacy background-filled SSIM (NOT body-only)
  * ``ssim_body_windowed`` - full SSIM map averaged over valid body windows
  * ``mae_outside_body_hu`` / ``rmse_outside_body_hu``

A perfect body reconstruction (MSE == 0) is represented explicitly as
``value_db=None, perfect=True, status="perfect"``. It is never silently mapped
to an arbitrary finite dB value. ``aggregate_psnr_body`` reports perfect and
empty-mask samples separately from the finite mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, uniform_filter
from skimage.metrics import structural_similarity as skimage_ssim

from scripts.phase4.models.losses import SobelOperators
from scripts.phase4.evaluation.metrics import norm_to_hu_np

DATA_RANGE = 2.0
BODY_HU_THRESHOLD = -900.0
DEFAULT_FCR_THRESHOLDS = (0.10, 0.15, 0.20)
DEFAULT_FCR_TOLERANCES = (1, 2, 3)


def _as_2d(a: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(a)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError("%s must be 2D or (1,H,W); got %s" % (name, arr.shape))
    return arr


def _validate_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s contains non-finite values" % name)


def _validate_mask(mask: np.ndarray, shape: tuple, name: str) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    if m.shape != shape:
        raise ValueError("%s shape %s != image shape %s" % (name, m.shape, shape))
    if m.dtype != np.bool_:
        m = m.astype(bool)
    return m


def body_mask_from_hu(reference_hu: np.ndarray,
                      threshold: float = BODY_HU_THRESHOLD) -> np.ndarray:
    """Body mask is strictly reference HU > threshold."""
    hu = _as_2d(reference_hu, "reference_hu")
    _validate_finite(hu, "reference_hu")
    return hu > float(threshold)


@dataclass(frozen=True)
class PSNRBodyResult:
    value_db: Optional[float]
    mse: float
    n_body_pixels: int
    status: str  # "ok" | "perfect" | "empty_mask"
    perfect: bool


def psnr_body_mse_db(pred_norm: np.ndarray,
                     target_norm: np.ndarray,
                     body_mask: np.ndarray) -> PSNRBodyResult:
    """Body-only PSNR using MSE over ``body_mask`` and data_range=2.0.

    Empty mask -> value_db=None, status="empty_mask".
    Zero MSE -> value_db=None, perfect=True, status="perfect".
    """
    p = _as_2d(pred_norm, "pred_norm")
    t = _as_2d(target_norm, "target_norm")
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    _validate_finite(p, "pred_norm")
    _validate_finite(t, "target_norm")
    mask = _validate_mask(body_mask, p.shape, "body_mask")

    n = int(mask.sum())
    if n == 0:
        return PSNRBodyResult(None, float("nan"), 0, "empty_mask", False)

    mse = float(np.mean((p[mask] - t[mask]) ** 2))
    if mse == 0.0:
        return PSNRBodyResult(None, 0.0, n, "perfect", True)

    value = float(10.0 * np.log10((DATA_RANGE ** 2) / mse))
    return PSNRBodyResult(value, mse, n, "ok", False)


def aggregate_psnr_body(results: Iterable[PSNRBodyResult]) -> dict:
    """Aggregate body PSNR without assigning a value to perfect samples.

    Returns the mean over finite (status="ok") values, plus explicit counts of
    perfect and empty-mask samples and the fraction of perfect samples among
    non-empty masks. Callers must report these counts.
    """
    items = list(results)
    finite = [r.value_db for r in items if r.status == "ok" and r.value_db is not None]
    n_perfect = sum(1 for r in items if r.status == "perfect")
    n_empty = sum(1 for r in items if r.status == "empty_mask")
    n_total = len(items)
    n_nonempty = n_total - n_empty
    return {
        "mean_db": float(np.mean(finite)) if finite else None,
        "n_total": n_total,
        "n_finite": len(finite),
        "n_perfect": n_perfect,
        "n_empty_mask": n_empty,
        "perfect_fraction_nonempty": (float(n_perfect) / n_nonempty) if n_nonempty else None,
        "definition": (
            "mean over finite body-MSE PSNR values; perfect reconstructions "
            "reported separately and never assigned an arbitrary dB cap"
        ),
    }


def ssim_bgfilled(pred_norm: np.ndarray,
                  target_norm: np.ndarray,
                  body_mask: np.ndarray) -> float:
    """Background-filled whole-image SSIM (legacy definition).

    Non-body pixels are set to -1.0 in BOTH images, then ordinary SSIM is
    computed over the whole image. This is NOT body-only SSIM: background
    windows contribute near-1 values, and boundary windows mix filled and body
    pixels. Use ``ssim_body_windowed`` for a body-focused estimate.
    """
    p = _as_2d(pred_norm, "pred_norm").copy()
    t = _as_2d(target_norm, "target_norm").copy()
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    _validate_finite(p, "pred_norm")
    _validate_finite(t, "target_norm")
    mask = _validate_mask(body_mask, p.shape, "body_mask")
    p[~mask] = -1.0
    t[~mask] = -1.0
    return float(skimage_ssim(t, p, data_range=DATA_RANGE))


def ssim_body_windowed(pred_norm: np.ndarray,
                       target_norm: np.ndarray,
                       body_mask: np.ndarray,
                       win_size: int = 7,
                       min_body_fraction: float = 0.5) -> Optional[float]:
    """Body-windowed SSIM.

    Computes the full SSIM map on the ORIGINAL (unfilled) images. A window is
    eligible iff:
      * its center pixel is inside the body mask,
      * at least ``min_body_fraction`` of the window lies inside the body,
      * the window is fully inside the image (centers at least
        ``win_size // 2`` pixels from every border).

    The returned value is the mean SSIM over eligible window centers. Returns
    None when no window is eligible.
    """
    if win_size % 2 != 1 or win_size < 3:
        raise ValueError("win_size must be odd and >= 3")
    p = _as_2d(pred_norm, "pred_norm")
    t = _as_2d(target_norm, "target_norm")
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    _validate_finite(p, "pred_norm")
    _validate_finite(t, "target_norm")
    mask = _validate_mask(body_mask, p.shape, "body_mask")

    _, smap = skimage_ssim(t, p, data_range=DATA_RANGE, full=True,
                           win_size=win_size)
    smap = np.asarray(smap)
    if smap.shape != p.shape:
        raise RuntimeError("unexpected SSIM map shape %s" % (smap.shape,))

    fraction = uniform_filter(mask.astype(np.float64), size=win_size,
                              mode="constant", cval=0.0)
    centers = mask & (fraction >= float(min_body_fraction))

    pad = win_size // 2
    interior = np.zeros_like(mask, dtype=bool)
    if p.shape[0] > 2 * pad and p.shape[1] > 2 * pad:
        interior[pad:p.shape[0] - pad, pad:p.shape[1] - pad] = True
    centers &= interior

    if not np.any(centers):
        return None
    return float(np.mean(smap[centers]))


def outside_body_hu_metrics(pred_hu: np.ndarray,
                            target_hu: np.ndarray,
                            outside_mask: Optional[np.ndarray] = None) -> dict:
    """MAE/RMSE in HU over the outside-body mask (reference HU <= -900).

    ``outside_mask`` may be supplied explicitly; otherwise it is the complement
    of ``target_hu > -900``. Empty mask returns None values and status.
    """
    p = _as_2d(pred_hu, "pred_hu")
    t = _as_2d(target_hu, "target_hu")
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    _validate_finite(p, "pred_hu")
    _validate_finite(t, "target_hu")

    if outside_mask is None:
        mask = t <= BODY_HU_THRESHOLD
    else:
        mask = _validate_mask(outside_mask, p.shape, "outside_mask")

    n = int(mask.sum())
    if n == 0:
        return {"mae_outside_body_hu": None, "rmse_outside_body_hu": None,
                "n_outside_body_pixels": 0, "outside_body_status": "empty_mask"}

    diff = p[mask] - t[mask]
    return {
        "mae_outside_body_hu": float(np.mean(np.abs(diff))),
        "rmse_outside_body_hu": float(np.sqrt(np.mean(diff ** 2))),
        "n_outside_body_pixels": n,
        "outside_body_status": "ok",
    }


def _sobel_magnitude_zero_padded(arr: np.ndarray) -> np.ndarray:
    """Historical Sobel behavior: F.conv2d(padding=1) with implicit zeros."""
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    sobel = SobelOperators().to(t.device)
    _, _, mag = sobel(t)
    return mag.squeeze().detach().cpu().numpy()


def _sobel_magnitude_reflect(arr: np.ndarray) -> np.ndarray:
    """Corrected Sobel behavior: reflect-pad by 1, then valid convolution.

    Reflection removes artificial gradients at image borders for constant
    regions. A genuine edge that coincides with the border is represented at
    the first interior pixel; the border pixel itself has zero gradient.
    """
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    sobel = SobelOperators().to(t.device)
    padded = F.pad(t, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, sobel.kx, padding=0)
    gy = F.conv2d(padded, sobel.ky, padding=0)
    mag = torch.sqrt(gx ** 2 + gy ** 2 + sobel.eps)
    return mag.squeeze().detach().cpu().numpy()


def _sobel_magnitude(arr: np.ndarray) -> np.ndarray:
    """Default corrected Sobel magnitude (reflection boundary policy)."""
    return _sobel_magnitude_reflect(arr)


def _fcr_key(threshold: float, tolerance: int) -> str:
    return "fcr_t%03d_d%d" % (int(round(threshold * 100)), int(tolerance))


def _fcr_grid_from_magnitudes(p_mag: np.ndarray,
                              t_mag: np.ndarray,
                              thresholds: Sequence[float],
                              tolerances: Sequence[int],
                              boundary_policy: str) -> dict:
    out = {"boundary_policy": boundary_policy}
    n_pred = int(np.sum(p_mag > min(thresholds)))
    out["n_predicted_edges_at_min_threshold"] = n_pred

    for th in thresholds:
        p_edge = p_mag > float(th)
        t_edge = t_mag > float(th)
        n_p = int(p_edge.sum())
        n_t = int(t_edge.sum())
        if n_p == 0:
            for tol in tolerances:
                out[_fcr_key(th, tol)] = 0.0
            continue
        if n_t == 0:
            for tol in tolerances:
                out[_fcr_key(th, tol)] = 1.0
            continue
        dist = distance_transform_edt(~t_edge)
        for tol in tolerances:
            false_edges = p_edge & (dist > float(tol))
            out[_fcr_key(th, tol)] = float(false_edges.sum()) / float(n_p)
    return out


def false_contour_rate_grid(pred_norm: np.ndarray,
                            target_norm: np.ndarray,
                            thresholds: Sequence[float] = DEFAULT_FCR_THRESHOLDS,
                            tolerances: Sequence[int] = DEFAULT_FCR_TOLERANCES) -> dict:
    """Nine-combination FCR grid with the corrected reflection boundary policy.

    Definition:
      * Sobel magnitude on normalized [-1,1] images with reflect padding.
      * Predicted edge: magnitude > threshold.
      * Reference edge: magnitude > threshold.
      * False edge: predicted edge whose Euclidean distance to the nearest
        reference edge is > tolerance pixels.
      * FCR = false edges / predicted edges; 0.0 when there are no predicted
        edges.
      * If there are predicted edges but NO reference edges, FCR = 1.0.

    This changes boundary behavior relative to the legacy zero-padded Sobel
    implementation. The legacy implementation is preserved as
    ``legacy_false_contour_rate_grid``.
    """
    p = _as_2d(pred_norm, "pred_norm")
    t = _as_2d(target_norm, "target_norm")
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    _validate_finite(p, "pred_norm")
    _validate_finite(t, "target_norm")
    return _fcr_grid_from_magnitudes(
        _sobel_magnitude_reflect(p), _sobel_magnitude_reflect(t),
        thresholds, tolerances, "reflect")


def legacy_false_contour_rate_grid(pred_norm: np.ndarray,
                                   target_norm: np.ndarray,
                                   thresholds: Sequence[float] = DEFAULT_FCR_THRESHOLDS,
                                   tolerances: Sequence[int] = DEFAULT_FCR_TOLERANCES) -> dict:
    """Historical zero-padded FCR implementation, kept for reproducibility.

    Do not use for the Phase 4.11.3 primary exploratory FCR analysis. Constant
    nonzero images can generate artificial border edges under zero padding.
    """
    p = _as_2d(pred_norm, "pred_norm")
    t = _as_2d(target_norm, "target_norm")
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    _validate_finite(p, "pred_norm")
    _validate_finite(t, "target_norm")
    return _fcr_grid_from_magnitudes(
        _sobel_magnitude_zero_padded(p), _sobel_magnitude_zero_padded(t),
        thresholds, tolerances, "zeros_legacy")


def corrected_restoration_metrics(pred_norm: np.ndarray,
                                  target_norm: np.ndarray,
                                  body_mask: Optional[np.ndarray] = None,
                                  include_windowed_ssim: bool = True) -> dict:
    """Flat metric bundle used by the proposed test runner.

    Global and contour metrics retain their existing definitions:
      * global PSNR/SSIM are whole-image, data_range=2.0;
      * contour MAE is mean |Sobel(pred) - Sobel(ref)| on normalized images.
    """
    p = _as_2d(pred_norm, "pred_norm")
    t = _as_2d(target_norm, "target_norm")
    if p.shape != t.shape:
        raise ValueError("pred/target shape mismatch: %s vs %s" % (p.shape, t.shape))
    _validate_finite(p, "pred_norm")
    _validate_finite(t, "target_norm")

    if body_mask is None:
        ref_hu = norm_to_hu_np(t)
        mask = ref_hu > BODY_HU_THRESHOLD
    else:
        mask = _validate_mask(body_mask, p.shape, "body_mask")

    ref_hu = norm_to_hu_np(t)
    pred_hu = norm_to_hu_np(p)

    psnr = psnr_body_mse_db(p, t, mask)
    hu_body = {"mae_body_hu": None, "rmse_body_hu": None, "n_body_pixels": 0}
    if int(mask.sum()) > 0:
        diff = pred_hu[mask] - ref_hu[mask]
        hu_body = {
            "mae_body_hu": float(np.mean(np.abs(diff))),
            "rmse_body_hu": float(np.sqrt(np.mean(diff ** 2))),
            "n_body_pixels": int(mask.sum()),
        }

    outside = outside_body_hu_metrics(pred_hu, ref_hu)

    smap = _sobel_magnitude(p)
    tmap = _sobel_magnitude(t)
    contour_mae = float(np.mean(np.abs(smap - tmap)))

    global_mse = float(np.mean((p - t) ** 2))
    if global_mse == 0.0:
        psnr_global = None
        psnr_global_status = "perfect"
    else:
        psnr_global = float(10.0 * np.log10((DATA_RANGE ** 2) / global_mse))
        psnr_global_status = "ok"

    out = {
        "psnr_global_db": psnr_global,
        "psnr_global_status": psnr_global_status,
        "fcr_boundary_policy": "reflect",
        "ssim_global": float(skimage_ssim(t, p, data_range=DATA_RANGE)),
        "psnr_body_mse_db": psnr.value_db,
        "psnr_body_mse": psnr.mse,
        "psnr_body_status": psnr.status,
        "psnr_body_perfect": psnr.perfect,
        "n_body_pixels": psnr.n_body_pixels,
        "ssim_bgfilled": ssim_bgfilled(p, t, mask),
        "contour_mae_sobel": contour_mae,
    }
    if include_windowed_ssim:
        out["ssim_body_windowed"] = ssim_body_windowed(p, t, mask)
    out.update(hu_body)
    out.update(outside)
    out.update(false_contour_rate_grid(p, t))
    return out
