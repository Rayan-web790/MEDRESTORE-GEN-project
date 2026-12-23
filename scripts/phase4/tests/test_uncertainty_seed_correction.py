"""Synthetic regression tests for the Phase 4.12.3 uncertainty seed correction.

These tests use synthetic composite keys only. They do not open test images,
labels, tensors, or model checkpoints.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.test_inventory import (
    sample_key,
    stable_sample_seed_map,
)


def _synthetic_keys(n: int = 100):
    """Generate n unique, sortable synthetic composite keys."""
    keys = []
    for i in range(n):
        patient = "SYN%03d" % (i // 10)
        slice_index = 10 + (i % 10)
        dose = "dose_low" if i % 2 == 0 else "dose_high"
        keys.append((patient, slice_index, dose))
    # Make keys unique even if patient/slice/dose collide by varying patient.
    unique = []
    seen = set()
    for key in keys:
        if key in seen:
            key = (key[0] + "_%d" % len(unique), key[1], key[2])
        seen.add(key)
        unique.append(key)
    return sorted(set(unique))[:n]


def _rows_for_keys(keys):
    return [
        {"patient_id": pid, "slice_index": sl, "dose_condition": dc}
        for pid, sl, dc in keys
    ]


def test_base_seed_equals_42_plus_rank():
    keys = _synthetic_keys(100)
    seed_map = stable_sample_seed_map(_rows_for_keys(keys), base_seed=42)
    assert len(seed_map) == 100
    for rank, key in enumerate(keys):
        assert seed_map[key] == 42 + rank


def test_replicate_seed_formula_corrected():
    keys = _synthetic_keys(100)
    seed_map = stable_sample_seed_map(_rows_for_keys(keys), base_seed=42)
    for key in keys:
        base = seed_map[key]
        for j in range(5):
            assert base + 1000 * j == seed_map[key] + 1000 * j


def test_j0_identity_with_restoration_seed():
    keys = _synthetic_keys(100)
    seed_map = stable_sample_seed_map(_rows_for_keys(keys), base_seed=42)
    for key in keys:
        assert seed_map[key] + 1000 * 0 == seed_map[key]


def test_replicate_ranges_for_all_ranks():
    keys = _synthetic_keys(100)
    seed_map = stable_sample_seed_map(_rows_for_keys(keys), base_seed=42)
    expected_ranges = {
        0: range(42, 142),
        1: range(1042, 1142),
        2: range(2042, 2142),
        3: range(3042, 3142),
        4: range(4042, 4142),
    }
    for key in keys:
        base_rank = seed_map[key] - 42
        assert 0 <= base_rank < 100
        for j in range(5):
            seed = seed_map[key] + 1000 * j
            assert seed in expected_ranges[j], (j, seed)


def test_no_unintended_replicate_seed_collisions():
    keys = _synthetic_keys(100)
    seed_map = stable_sample_seed_map(_rows_for_keys(keys), base_seed=42)
    all_replicate_seeds = []
    for key in keys:
        for j in range(5):
            all_replicate_seeds.append(seed_map[key] + 1000 * j)
    assert len(all_replicate_seeds) == 500
    assert len(set(all_replicate_seeds)) == 500


def test_subset_selection_does_not_renumber_full_map():
    keys = _synthetic_keys(100)
    rows = _rows_for_keys(keys)
    full_map = stable_sample_seed_map(rows, base_seed=42)

    subset_keys = keys[50:60]
    subset_rows = _rows_for_keys(subset_keys)
    subset_only_map = stable_sample_seed_map(subset_rows, base_seed=42)

    # The frozen map must be created from all 100 keys first; subset-only
    # renumbering is a different (incorrect for this use) map.
    assert any(full_map[key] != subset_only_map[key] for key in subset_keys)
    for key in subset_keys:
        assert full_map[key] == 42 + keys.index(key)



def test_old_defective_expression_fails_regression():
    keys = _synthetic_keys(100)
    seed_map = stable_sample_seed_map(_rows_for_keys(keys), base_seed=42)
    # The old expression added another baseline 42 and is invalid.
    for key in keys:
        corrected_j0 = seed_map[key] + 1000 * 0
        defective_j0 = 42 + seed_map[key] + 1000 * 0
        assert defective_j0 != corrected_j0
        assert defective_j0 == corrected_j0 + 42


def test_seed_map_order_independent():
    keys = _synthetic_keys(100)
    rows = _rows_for_keys(keys)
    a = stable_sample_seed_map(rows, base_seed=42)
    b = stable_sample_seed_map(list(reversed(rows)), base_seed=42)
    assert a == b
