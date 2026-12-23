"""Synthetic tests for paired complete-case analysis and statistical hierarchy."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.evaluation.paired_analysis import (
    PairedAnalysisError,
    paired_complete_case,
    summarize_arm,
)
from scripts.phase4.evaluation.statistical_plan import (
    CO_PRIMARY_METRICS,
    HOLM_FAMILY_SIZE,
    PAIRWISE_CONTRASTS,
    SIGN_FLIP_MIN_P,
    holm_adjust,
    hypothesis_family,
)


def _record(key, patient, arm, value, status="ok", reason=None):
    return {
        "sample_key": key,
        "patient_id": patient,
        "arm": arm,
        "metric_value": value,
        "status": status,
        "failure_reason": reason,
    }


def test_partial_failure_counts_and_reasons():
    rows = [
        _record("s1", "P1", "A", 1.0),
        _record("s2", "P1", "A", 2.0),
        _record("s3", "P2", "A", None, "failed", "non_finite_output"),
        _record("s1", "P1", "B", 0.5),
        _record("s2", "P1", "B", 1.0),
        _record("s3", "P2", "B", 0.0),
    ]
    a = summarize_arm(rows, "A")
    assert (a["attempted"], a["valid"], a["failed"]) == (3, 2, 1)
    assert a["failure_reasons"] == {"non_finite_output": 1}


def test_paired_complete_case_uses_only_common_valid_keys():
    rows = [
        _record("s1", "P1", "A", 1.0),
        _record("s2", "P1", "A", 3.0),
        _record("s1", "P1", "B", 0.0),
        _record("s3", "P2", "B", 9.0),
    ]
    out = paired_complete_case(rows, "A", "B", planned_pairs=2)
    assert out["n_pairs"] == 1
    assert out["used_keys"] == ("s1",)
    assert out["patient_diffs"] == {"P1": 1.0}
    assert out["complete_case"] is False
    assert out["pair_deviation"] == 1


def test_patient_with_no_valid_observation_is_excluded_and_reported():
    rows = [
        _record("s1", "P1", "A", 1.0),
        _record("s1", "P1", "B", 0.0),
        _record("s2", "P2", "A", None, "failed", "load_failure"),
        _record("s2", "P2", "B", 0.0),
    ]
    out = paired_complete_case(rows, "A", "B", planned_pairs=2,
                               expected_patients=("P1", "P2"))
    assert out["n_pairs"] == 1
    assert out["n_patient_clusters"] == 1
    assert out["missing_patients"] == ("P2",)
    assert out["pair_deviation"] == 1


def test_failed_metric_is_never_treated_as_zero():
    rows = [
        _record("s1", "P1", "A", None, "failed", "bad"),
        _record("s1", "P1", "B", 0.0),
    ]
    out = paired_complete_case(rows, "A", "B", planned_pairs=1)
    assert out["n_pairs"] == 0
    assert out["patient_effects"] == ()


def test_duplicate_valid_key_rejected():
    rows = [
        _record("s1", "P1", "A", 1.0),
        _record("s1", "P1", "A", 2.0),
    ]
    with pytest.raises(PairedAnalysisError):
        summarize_arm(rows, "A")


def test_statistical_family_is_five_contrasts_by_three_metrics():
    assert len(PAIRWISE_CONTRASTS) == 5
    assert len(CO_PRIMARY_METRICS) == 3
    assert HOLM_FAMILY_SIZE == 15
    assert len(hypothesis_family()) == 15
    assert SIGN_FLIP_MIN_P == pytest.approx(0.0625)


def test_holm_adjustment_cannot_reduce_p_values():
    raw = [0.001, 0.04, 0.03, 0.2, 0.5]
    adj = holm_adjust(raw)
    assert all(a >= r for a, r in zip(adj, raw))
    assert all(0.0 <= a <= 1.0 for a in adj)
