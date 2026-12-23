"""
MedRestore Gen - Phase 4.11.3 missing-sample and paired-comparison accounting.

Rules:
  * failure = no finite metric because loading/contract/inference/metric failed;
  * no imputation;
  * paired effects use only the intersection of valid sample keys for both arms;
  * patient effects are means over that patient's retained paired keys;
  * if fewer than the planned 100 pairs survive, report the deviation explicitly;
  * never report an "all-attempted" metric when failed samples have no metric.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Mapping, Optional, Sequence

PLANNED_TEST_PAIRS = 100
PLANNED_PATIENTS = 5


class PairedAnalysisError(ValueError):
    __test__ = False


def summarize_arm(records: Iterable[Mapping], arm: str) -> dict:
    attempted = 0
    valid = 0
    failed = 0
    reasons = Counter()
    keys = set()
    for row in records:
        if str(row.get("arm")) != str(arm):
            continue
        attempted += 1
        key = row.get("sample_key")
        if key in keys:
            raise PairedAnalysisError("duplicate sample key %s for arm %s" % (key, arm))
        keys.add(key)
        value = row.get("metric_value")
        ok = (str(row.get("status")) == "ok"
              and value is not None
              and isinstance(value, (int, float))
              and math.isfinite(float(value)))
        if ok:
            valid += 1
        else:
            failed += 1
            reasons[str(row.get("failure_reason") or row.get("status") or "unknown")] += 1
    if attempted != valid + failed:
        raise PairedAnalysisError("internal count mismatch for arm %s" % arm)
    return {
        "arm": str(arm),
        "attempted": attempted,
        "valid": valid,
        "failed": failed,
        "failure_reasons": dict(reasons),
        "valid_keys": keys,
    }


def _valid_metric_map(records: Iterable[Mapping], arm: str) -> dict:
    out = {}
    for row in records:
        if str(row.get("arm")) != str(arm):
            continue
        value = row.get("metric_value")
        if (str(row.get("status")) == "ok"
                and value is not None
                and isinstance(value, (int, float))
                and math.isfinite(float(value))):
            key = row.get("sample_key")
            if key in out:
                raise PairedAnalysisError("duplicate valid key %s for arm %s" % (key, arm))
            out[key] = float(value)
    return out


def paired_complete_case(records: Iterable[Mapping],
                         candidate_arm: str,
                         comparator_arm: str,
                         planned_pairs: int = PLANNED_TEST_PAIRS,
                         expected_patients: Optional[Sequence[str]] = None) -> dict:
    """Patient-level paired differences on the common valid sample set."""
    rows = list(records)
    candidate = _valid_metric_map(rows, candidate_arm)
    comparator = _valid_metric_map(rows, comparator_arm)
    common = sorted(set(candidate) & set(comparator), key=str)

    by_patient = {}
    for key in common:
        patient = None
        for row in rows:
            if row.get("sample_key") == key and str(row.get("arm")) == str(candidate_arm):
                patient = str(row.get("patient_id"))
                break
        if patient is None:
            raise PairedAnalysisError("no patient_id for valid key %s" % (key,))
        by_patient.setdefault(patient, []).append(candidate[key] - comparator[key])

    patient_diffs = {
        pid: float(sum(vals) / len(vals))
        for pid, vals in sorted(by_patient.items())
    }
    expected = tuple(str(p) for p in expected_patients) if expected_patients else tuple(sorted(patient_diffs))
    missing_patients = tuple(p for p in expected if p not in patient_diffs)

    n_pairs = len(common)
    deviation = int(planned_pairs) - n_pairs
    return {
        "candidate_arm": str(candidate_arm),
        "comparator_arm": str(comparator_arm),
        "n_pairs": n_pairs,
        "planned_pairs": int(planned_pairs),
        "pair_deviation": deviation,
        "complete_case": n_pairs == int(planned_pairs),
        "n_patient_clusters": len(patient_diffs),
        "planned_patient_clusters": PLANNED_PATIENTS,
        "missing_patients": missing_patients,
        "patient_diffs": patient_diffs,
        "patient_effects": tuple(patient_diffs.values()),
        "used_keys": tuple(common),
        "rule": (
            "effects computed only on common valid paired keys, then averaged "
            "within patient; failed samples are never imputed"
        ),
    }
