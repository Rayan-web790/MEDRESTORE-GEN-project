"""Synthetic tests for the two segmentation experiment matrices."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.segmentation_experiment import (
    ExperimentError,
    RESTORATION_UTILITY_ARMS,
    downstream_matrix,
    restoration_utility_matrix,
    validate_downstream_matrix,
    validate_restoration_utility_matrix,
)


def test_downstream_matrix_has_18_exact_condition_seed_combinations():
    matrix = downstream_matrix()
    assert len(matrix) == 18
    validate_downstream_matrix(matrix)
    assert len({(r["condition"], r["seed"]) for r in matrix}) == 18
    assert {r["seed"] for r in matrix} == {42, 43, 44}
    assert len({r["condition"] for r in matrix}) == 6


def test_downstream_matrix_rejects_unintended_combination():
    matrix = downstream_matrix()
    matrix[0] = dict(matrix[0], condition="unintended")
    with pytest.raises(ExperimentError):
        validate_downstream_matrix(matrix)


def test_downstream_matrix_rejects_duplicate():
    matrix = downstream_matrix()
    matrix[1] = dict(matrix[0])
    with pytest.raises(ExperimentError):
        validate_downstream_matrix(matrix)


def test_restoration_utility_uses_six_arms_and_one_segmenter():
    matrix = restoration_utility_matrix()
    assert len(matrix) == 6
    assert tuple(r["arm"] for r in matrix) == RESTORATION_UTILITY_ARMS
    validate_restoration_utility_matrix(matrix)
    assert len({r["segmentation_checkpoint_sha256"] for r in matrix}) == 1
    assert all(r["retrain_segmenter"] is False for r in matrix)


def test_restoration_utility_rejects_unintended_arm():
    matrix = restoration_utility_matrix()
    matrix[-1] = dict(matrix[-1], arm="Model_B")
    with pytest.raises(ExperimentError):
        validate_restoration_utility_matrix(matrix)


def test_restoration_utility_rejects_two_segmenters():
    matrix = restoration_utility_matrix()
    matrix[0] = dict(matrix[0], segmentation_checkpoint_sha256="c" * 64)
    with pytest.raises(ExperimentError):
        validate_restoration_utility_matrix(matrix)


def test_restoration_utility_rejects_retraining_flag():
    matrix = restoration_utility_matrix()
    matrix[0] = dict(matrix[0], retrain_segmenter=True)
    with pytest.raises(ExperimentError):
        validate_restoration_utility_matrix(matrix)
