"""Synthetic tests for the fixed checkpoint registry structure."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.checkpoint_registry import (
    DOWNSTREAM_CHECKPOINTS,
    DOWNSTREAM_CONDITIONS,
    DOWNSTREAM_SEEDS,
    RESTORATION_CHECKPOINTS,
    RegistryError,
    downstream_entry,
    restoration_entry,
    validate_registry,
)


def test_registry_has_four_restoration_and_eighteen_downstream_entries():
    assert set(RESTORATION_CHECKPOINTS) == {"A", "C_lambda_0.05",
                                            "C_lambda_0.10", "P2"}
    assert len(DOWNSTREAM_CHECKPOINTS) == 18
    assert set(DOWNSTREAM_CHECKPOINTS) == {
        (c, s) for c in DOWNSTREAM_CONDITIONS for s in DOWNSTREAM_SEEDS
    }
    validate_registry()


def test_registry_rejects_unknown_lookup():
    with pytest.raises(RegistryError):
        restoration_entry("Model_B")
    with pytest.raises(RegistryError):
        downstream_entry("not_a_condition", 42)
    with pytest.raises(RegistryError):
        downstream_entry("real_only", 45)


def test_registry_rejects_missing_entry_and_bad_hash():
    bad = dict(RESTORATION_CHECKPOINTS)
    bad.pop("A")
    with pytest.raises(RegistryError):
        validate_registry(restoration=bad)

    bad2 = {k: dict(v) for k, v in RESTORATION_CHECKPOINTS.items()}
    bad2["A"]["sha256"] = "not-a-hash"
    with pytest.raises(RegistryError):
        validate_registry(restoration=bad2)


def test_registry_paths_are_unique():
    paths = [v["path"] for v in RESTORATION_CHECKPOINTS.values()]
    paths += [v["path"] for v in DOWNSTREAM_CHECKPOINTS.values()]
    assert len(paths) == len(set(paths))
