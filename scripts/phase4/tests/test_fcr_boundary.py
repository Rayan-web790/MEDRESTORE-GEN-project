"""Synthetic regression tests for the corrected FCR reflection boundary policy."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.metrics_corrected import (
    false_contour_rate_grid,
    legacy_false_contour_rate_grid,
)


def _fcr_values(grid):
    return {k: v for k, v in grid.items() if k.startswith("fcr_")}


def test_constant_nonzero_image_has_no_reflected_boundary_edges():
    const = np.full((32, 32), 0.37, dtype=np.float32)
    grid = false_contour_rate_grid(const, const)
    assert grid["boundary_policy"] == "reflect"
    assert grid["n_predicted_edges_at_min_threshold"] == 0
    assert all(v == 0.0 for v in _fcr_values(grid).values())

    legacy = legacy_false_contour_rate_grid(const, const)
    assert legacy["n_predicted_edges_at_min_threshold"] > 0


def test_genuine_interior_edge_is_retained():
    ref = np.full((32, 32), -1.0, dtype=np.float32)
    ref[:, 16:] = 1.0
    grid = false_contour_rate_grid(ref, ref)
    assert grid["n_predicted_edges_at_min_threshold"] > 0
    assert all(v == 0.0 for v in _fcr_values(grid).values())


def test_boundary_edge_is_shifted_to_first_interior_pixel():
    ref = np.full((32, 32), -1.0, dtype=np.float32)
    ref[:, 0] = 1.0
    grid = false_contour_rate_grid(ref, ref)
    # Reflection preserves the edge signal at the first interior column, so it
    # is still detected; the boundary pixel itself has zero gradient.
    assert grid["n_predicted_edges_at_min_threshold"] > 0
    assert all(v == 0.0 for v in _fcr_values(grid).values())


def test_empty_predicted_and_reference_cases_remain_explicit():
    ref = np.full((32, 32), -1.0, dtype=np.float32)
    ref[:, 16:] = 1.0
    pred_empty = np.full_like(ref, -1.0)
    g1 = false_contour_rate_grid(pred_empty, ref)
    assert all(v == 0.0 for v in _fcr_values(g1).values())

    ref_empty = np.zeros((32, 32), dtype=np.float32)
    pred_edge = np.full((32, 32), -1.0, dtype=np.float32)
    pred_edge[:, 16:] = 1.0
    g2 = false_contour_rate_grid(pred_edge, ref_empty)
    assert all(v == 1.0 for v in _fcr_values(g2).values())


def test_all_nine_threshold_tolerance_combinations_present():
    a = np.zeros((16, 16), dtype=np.float32)
    grid = false_contour_rate_grid(a, a)
    assert len(_fcr_values(grid)) == 9
    for th in ("010", "015", "020"):
        for tol in ("1", "2", "3"):
            assert "fcr_t%s_d%s" % (th, tol) in grid
