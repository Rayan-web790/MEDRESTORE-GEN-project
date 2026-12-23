"""Synthetic unit tests for Phase 4.11.2 corrected restoration metrics."""

import os
import sys
import warnings

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.metrics import compute_uncertainty_maps
from scripts.phase4.evaluation.metrics import norm_to_hu_np
from scripts.phase4.evaluation.metrics_corrected import (
    aggregate_psnr_body,
    corrected_restoration_metrics,
    false_contour_rate_grid,
    outside_body_hu_metrics,
    psnr_body_mse_db,
    ssim_bgfilled,
    ssim_body_windowed,
)


def _phantom(seed=0, h=32, w=32):
    rng = np.random.default_rng(seed)
    ref = rng.normal(0.0, 0.2, size=(h, w)).astype(np.float32)
    mask = np.zeros((h, w), dtype=bool)
    mask[8:24, 8:24] = True
    return ref, mask


def test_identical_images_are_perfect_not_60db():
    ref, mask = _phantom()
    res = psnr_body_mse_db(ref, ref, mask)
    assert res.perfect is True
    assert res.status == "perfect"
    assert res.value_db is None
    assert res.mse == 0.0
    agg = aggregate_psnr_body([res])
    assert agg["mean_db"] is None
    assert agg["n_perfect"] == 1
    assert agg["n_finite"] == 0


def test_error_inside_body_only():
    ref, mask = _phantom(1)
    pred = ref.copy()
    pred[mask] += 0.1
    res = psnr_body_mse_db(pred, ref, mask)
    assert res.status == "ok"
    assert res.value_db is not None and np.isfinite(res.value_db)
    outside = outside_body_hu_metrics(norm_to_hu_np(pred), norm_to_hu_np(ref),
                                      outside_mask=~mask)
    assert outside["mae_outside_body_hu"] == pytest.approx(0.0, abs=1e-9)


def test_error_outside_body_only_does_not_change_body_psnr():
    ref, mask = _phantom(2)
    pred = ref.copy()
    pred[~mask] += 0.8
    res = psnr_body_mse_db(pred, ref, mask)
    assert res.perfect is True
    outside = outside_body_hu_metrics(norm_to_hu_np(pred), norm_to_hu_np(ref),
                                      outside_mask=~mask)
    assert outside["mae_outside_body_hu"] > 0.0


def test_empty_body_mask_is_explicit():
    ref, _ = _phantom(3)
    empty = np.zeros_like(ref, dtype=bool)
    res = psnr_body_mse_db(ref, ref, empty)
    assert res.status == "empty_mask"
    assert res.value_db is None
    assert res.n_body_pixels == 0
    agg = aggregate_psnr_body([res])
    assert agg["n_empty_mask"] == 1
    assert agg["mean_db"] is None


def test_constant_images():
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    ref = np.full((32, 32), 0.1, dtype=np.float32)
    same = psnr_body_mse_db(ref, ref, mask)
    assert same.perfect is True
    other = psnr_body_mse_db(np.full_like(ref, 0.2), ref, mask)
    assert other.status == "ok" and other.value_db is not None


def test_non_finite_inputs_rejected():
    ref, mask = _phantom(4)
    bad = ref.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        psnr_body_mse_db(bad, ref, mask)
    with pytest.raises(ValueError):
        ssim_bgfilled(bad, ref, mask)


def test_background_area_does_not_artificially_improve_body_psnr():
    ref, mask = _phantom(5)
    pred_a = ref.copy()
    pred_b = ref.copy()
    pred_a[mask] += 0.1
    pred_b[mask] += 0.1
    pred_b[~mask] += 0.9  # much worse background, same body error
    ra = psnr_body_mse_db(pred_a, ref, mask)
    rb = psnr_body_mse_db(pred_b, ref, mask)
    assert ra.value_db == pytest.approx(rb.value_db, rel=0, abs=1e-12)


def test_bgfilled_ssim_ignores_background_errors_but_is_not_body_only():
    ref, mask = _phantom(6)
    pred = ref.copy()
    pred[~mask] += 1.0  # deliberately wrong background
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = ssim_bgfilled(pred, ref, mask)
    assert value == pytest.approx(1.0, abs=1e-6)


def test_windowed_ssim_returns_value_and_none_for_tiny_body():
    ref, mask = _phantom(7)
    pred = ref + 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = ssim_body_windowed(pred, ref, mask)
    assert value is not None and np.isfinite(value)

    tiny = np.zeros_like(mask, dtype=bool)
    tiny[16, 16] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ssim_body_windowed(pred, ref, tiny) is None


def test_windowed_ssim_excludes_windows_touching_border():
    ref, _ = _phantom(9)
    pred = ref + 0.01
    border_only = np.zeros_like(ref, dtype=bool)
    border_only[0:4, 0:4] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ssim_body_windowed(pred, ref, border_only) is None


def test_aggregate_mixes_perfect_and_finite():
    ref, mask = _phantom(10)
    good = psnr_body_mse_db(ref, ref, mask)
    bad = ref.copy()
    bad[mask] += 0.2
    finite = psnr_body_mse_db(bad, ref, mask)
    agg = aggregate_psnr_body([good, finite])
    assert agg["n_total"] == 2
    assert agg["n_perfect"] == 1
    assert agg["n_finite"] == 1
    assert agg["mean_db"] == pytest.approx(finite.value_db)


def test_outside_body_default_hu_threshold():
    ref_hu = np.zeros((8, 8), dtype=np.float32)
    ref_hu[:, :4] = -950.0
    pred_hu = ref_hu.copy()
    pred_hu[:, :4] += 10.0
    out = outside_body_hu_metrics(pred_hu, ref_hu)
    assert out["n_outside_body_pixels"] == 32
    assert out["mae_outside_body_hu"] == pytest.approx(10.0)


def test_corrected_bundle_has_required_keys():
    ref, mask = _phantom(8)
    pred = ref + 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = corrected_restoration_metrics(pred, ref, mask)
    for key in ("psnr_global_db", "ssim_global", "psnr_body_mse_db",
                "psnr_body_status", "ssim_bgfilled", "ssim_body_windowed",
                "mae_body_hu", "rmse_body_hu", "mae_outside_body_hu",
                "rmse_outside_body_hu", "contour_mae_sobel"):
        assert key in out


def _step_image(h=15, w=15, edge_col=7):
    arr = np.full((h, w), -1.0, dtype=np.float32)
    arr[:, edge_col:] = 1.0
    return arr


def test_fcr_identical_images_zero():
    ref = _step_image()
    grid = false_contour_rate_grid(ref, ref)
    assert len([k for k in grid if k.startswith("fcr_")]) == 9
    for k, v in grid.items():
        if k.startswith("fcr_"):
            assert v == 0.0


def test_fcr_empty_predicted_edges_zero():
    ref = _step_image()
    pred = np.full_like(ref, -1.0)
    grid = false_contour_rate_grid(pred, ref)
    for k, v in grid.items():
        if k.startswith("fcr_"):
            assert v == 0.0


def test_fcr_empty_reference_edges_is_one_when_predicted_edges_exist():
    ref = np.zeros((15, 15), dtype=np.float32)  # zero padding -> no Sobel edges
    pred = _step_image()
    grid = false_contour_rate_grid(pred, ref)
    for k, v in grid.items():
        if k.startswith("fcr_"):
            assert v == 1.0


def test_fcr_tolerance_reduces_false_rate_for_known_offset():
    ref = _step_image(edge_col=5)
    pred = _step_image(edge_col=8)
    grid = false_contour_rate_grid(pred, ref)
    assert grid["fcr_t010_d1"] >= grid["fcr_t010_d3"]
    assert grid["fcr_t015_d1"] >= grid["fcr_t015_d2"]


def test_uncertainty_k1_std_is_zero():
    a = torch.zeros(1, 8, 8)
    mean, std = compute_uncertainty_maps([a])
    assert torch.equal(mean, a)
    assert torch.equal(std, torch.zeros_like(a))


def test_uncertainty_k5_mean_and_sample_sd():
    torch.manual_seed(0)
    samples = [torch.randn(1, 8, 8) for _ in range(5)]
    mean, std = compute_uncertainty_maps(samples)
    stacked = torch.stack(samples, dim=0)
    assert torch.allclose(mean, stacked.mean(dim=0))
    assert torch.allclose(std, stacked.std(dim=0, unbiased=True))


def test_uncertainty_shape_mismatch_and_nonfinite():
    with pytest.raises(ValueError):
        compute_uncertainty_maps([torch.zeros(1, 8, 8), torch.zeros(1, 8, 7)])
    bad = torch.zeros(1, 8, 8)
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        compute_uncertainty_maps([bad])


def test_uncertainty_is_reproducible():
    samples = [torch.ones(1, 4, 4) * i for i in range(5)]
    m1, s1 = compute_uncertainty_maps(samples)
    m2, s2 = compute_uncertainty_maps(samples)
    assert torch.equal(m1, m2) and torch.equal(s1, s2)
