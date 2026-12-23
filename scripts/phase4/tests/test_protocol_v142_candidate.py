"""Phase 4.11.5 synthetic tests: v1.4.2 candidate schema and seed protocol.

No patient data is read here. The only real files touched are the two protocol
JSON documents and the evaluation code modules; all seed fixtures are synthetic.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random

import pytest

from scripts.phase4.evaluation.checkpoint_registry import (
    DOWNSTREAM_CHECKPOINTS,
    DOWNSTREAM_CONDITIONS,
    DOWNSTREAM_SEEDS,
    RESTORATION_CHECKPOINTS,
    RESTORATION_UTILITY_SEG_CHECKPOINT,
)
from scripts.phase4.evaluation.paired_analysis import paired_complete_case
from scripts.phase4.evaluation.segmentation_experiment import (
    downstream_matrix,
    restoration_utility_matrix,
)
from scripts.phase4.evaluation.segmentation_metrics import patient_balanced_summary
from scripts.phase4.evaluation.statistical_plan import (
    CO_PRIMARY_METRICS,
    HOLM_FAMILY_SIZE,
    PAIRWISE_CONTRASTS,
    SIGN_FLIP_MIN_P,
    hypothesis_family,
)
from scripts.phase4.evaluation.test_inventory import stable_sample_seed_map

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
FROZEN_PATH = os.path.join(ROOT, "configs", "phase4", "frozen_evaluation_protocol_v1.4.1-amended.json")
CANDIDATE_PATH = os.path.join(
    ROOT, "configs", "phase4", "frozen_evaluation_protocol_v1.4.2-pretest-candidate.json")
CREATOR_PATH = os.path.join(
    ROOT, "scripts", "phase4", "audit", "phase4_11_5_create_protocol_v1_4_2_candidate.py")

FROZEN_SHA256 = "74f637ac3f40a00fb269373549eae39cbe01280011e6d6d9f342ba6f7438b05e"
FROZEN_SECTIONS_EXPECTED_CHANGED = ("protocol_version", "status", "amendment_history")
REQUIRED_ADDED_SECTIONS = (
    "candidate_metadata",
    "corrected_restoration_metrics",
    "false_contour_rate_sensitivity_grid",
    "evaluation_cohort_and_test_isolation",
    "evaluation_arms",
    "aggregation_and_missing_data",
    "checkpoint_registry_and_verification",
    "evaluation_seed_protocol",
    "inference_settings_addendum",
    "confirmatory_and_exploratory_statistics",
    "checkpoint_selection_vs_test_estimand",
    "pseudo_label_task_scope",
    "output_isolation_and_safeguards",
    "code_reconciliation_map",
    "pretest_checklist",
)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def frozen() -> dict:
    with open(FROZEN_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def candidate() -> dict:
    with open(CANDIDATE_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _registry_digest(restoration, downstream) -> str:
    payload = {
        "restoration": {k: [v["path"], v["sha256"]] for k, v in sorted(restoration.items())},
        "downstream": {
            "%s|%d" % (k[0], k[1]): [v["path"], v["sha256"]]
            for k, v in sorted(downstream.items())
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Frozen immutability and candidate status
# ---------------------------------------------------------------------------
def test_frozen_protocol_is_unchanged():
    assert _sha256(FROZEN_PATH) == FROZEN_SHA256


def test_candidate_exists_and_is_not_frozen(candidate):
    assert candidate["protocol_version"] == "1.4.2-pretest-candidate"
    assert candidate["status"] == "CANDIDATE_NOT_FROZEN"
    assert candidate["candidate_metadata"]["frozen"] is False
    assert candidate["candidate_metadata"]["test_authorized"] is False
    assert candidate["candidate_metadata"]["requires_explicit_user_approval_before_test_access"] is True


def test_candidate_records_frozen_predecessor(candidate, frozen):
    assert candidate["candidate_metadata"]["frozen_predecessor_sha256"] == FROZEN_SHA256
    entry = candidate["amendment_history"][-1]
    assert entry["version"] == "1.4.2-pretest-candidate"
    assert entry["previous_version"] == frozen["protocol_version"]
    assert entry["previous_sha256"] == FROZEN_SHA256
    assert entry["status"] == "CANDIDATE_NOT_FROZEN"


def test_candidate_preserves_every_frozen_section(candidate, frozen):
    for key, value in frozen.items():
        if key in FROZEN_SECTIONS_EXPECTED_CHANGED:
            continue
        assert candidate[key] == value, key
    assert candidate["amendment_history"][:-1] == frozen["amendment_history"]


def test_candidate_has_all_required_sections(candidate):
    for key in REQUIRED_ADDED_SECTIONS:
        assert key in candidate, key


def test_candidate_is_reproducible_from_creator(frozen):
    spec = importlib.util.spec_from_file_location("phase4_11_5_creator", CREATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rebuilt = module.build_candidate(frozen)
    assert json.dumps(rebuilt, indent=1) + "\n" == open(
        CANDIDATE_PATH, "r", encoding="utf-8").read()


# ---------------------------------------------------------------------------
# Registry reconciliation
# ---------------------------------------------------------------------------
def test_candidate_registry_digest_matches_code(candidate):
    recorded = candidate["checkpoint_registry_and_verification"]["registry_digest_sha256"]
    assert recorded == _registry_digest(RESTORATION_CHECKPOINTS, DOWNSTREAM_CHECKPOINTS)


def test_candidate_registry_counts_match_code(candidate):
    section = candidate["checkpoint_registry_and_verification"]
    assert section["restoration_checkpoints"] == len(RESTORATION_CHECKPOINTS) == 4
    assert section["downstream_checkpoints"] == len(DOWNSTREAM_CHECKPOINTS) == 18
    assert section["total"] == 22


def test_candidate_arms_match_experiment_matrices(candidate):
    arms = candidate["evaluation_arms"]
    assert set(arms["restoration"]["checkpoints"]) == set(RESTORATION_CHECKPOINTS)
    assert arms["restoration"]["total_arms"] == 5
    assert arms["downstream_augmentation"]["conditions"] == list(DOWNSTREAM_CONDITIONS)
    assert arms["downstream_augmentation"]["seeds"] == list(DOWNSTREAM_SEEDS)
    assert arms["downstream_augmentation"]["checkpoints"] == 18
    assert len(downstream_matrix()) == 18
    utility = restoration_utility_matrix()
    assert len(utility) == 6
    assert {row["arm"] for row in utility} == set(arms["restoration_utility"]["arms"])
    condition, seed = RESTORATION_UTILITY_SEG_CHECKPOINT
    assert arms["restoration_utility"]["segmenter"] == {"condition": condition, "seed": seed}
    for row in utility:
        assert row["retrain_segmenter"] is False
        assert row["fine_tune_segmenter"] is False


def test_candidate_test_estimand_matches_experiment_metric(candidate):
    rows = downstream_matrix()
    assert {r["primary_metric"] for r in rows} == {"patient_balanced_macro_dice"}
    assert candidate["checkpoint_selection_vs_test_estimand"]["test_estimand"]["metric"] == \
        "patient_balanced_macro_dice"
    selection = candidate["checkpoint_selection_vs_test_estimand"]["checkpoint_selection"]
    assert selection["metric"] == "mean_dice_macro"
    assert selection["test_data_used"] is False


# ---------------------------------------------------------------------------
# Statistical plan reconciliation
# ---------------------------------------------------------------------------
def test_candidate_contrasts_match_statistical_plan(candidate):
    stats = candidate["confirmatory_and_exploratory_statistics"]
    assert len(stats["contrasts"]) == 5
    assert tuple((c["candidate"], c["comparator"]) for c in stats["contrasts"]) == \
        PAIRWISE_CONTRASTS


def test_candidate_hypotheses_match_code_family(candidate):
    stats = candidate["confirmatory_and_exploratory_statistics"]
    assert stats["hypothesis_family_size"] == HOLM_FAMILY_SIZE == 15
    assert len(stats["hypotheses"]) == 15
    recorded = [(h["candidate"], h["comparator"], h["metric"], h["direction"])
                for h in stats["hypotheses"]]
    expected = [(h["contrast"][0], h["contrast"][1], h["metric"], h["direction"])
                for h in hypothesis_family()]
    assert recorded == expected


def test_candidate_co_primary_metrics_match_code(candidate):
    recorded = candidate["confirmatory_and_exploratory_statistics"]["co_primary_metrics"]
    assert recorded == [m["name"] for m in CO_PRIMARY_METRICS]


def test_candidate_sign_flip_floor_prevents_p_below_005(candidate):
    test = candidate["confirmatory_and_exploratory_statistics"]["test"]
    assert test["minimum_attainable_p"] == SIGN_FLIP_MIN_P == 0.0625
    assert test["minimum_attainable_p"] > 0.05
    assert test["patterns"] == 32


def test_candidate_rejects_confirmatory_significance_language(candidate):
    stats = candidate["confirmatory_and_exploratory_statistics"]
    assert stats["multiplicity"]["status"] == "EXPLORATORY"
    combined = (stats["multiplicity"]["statement"] + " " +
                stats["multiplicity"]["distinction"]).lower()
    assert "confirmatory" in combined and "not attempted" in combined
    language = " ".join(stats["reporting_language_rules"]).lower()
    assert "never" in language
    assert "p < 0.05" in language


# ---------------------------------------------------------------------------
# Metric definitions and FCR grid
# ---------------------------------------------------------------------------
def test_candidate_documents_implemented_metric_names(candidate):
    documented = set(candidate["corrected_restoration_metrics"]["metrics"])
    for name in ("psnr_body_mse_db", "mae_body_hu", "rmse_body_hu", "psnr_global_db",
                 "ssim_global", "ssim_bgfilled", "ssim_body_windowed",
                 "mae_outside_body_hu", "rmse_outside_body_hu", "contour_mae_sobel"):
        assert name in documented, name
    assert candidate["corrected_restoration_metrics"]["metrics"]["ssim_body"]["status"] == \
        "NOT DEFINED BY FROZEN PROTOCOL"


def test_candidate_fcr_grid_is_nine_cells(candidate):
    grid = candidate["false_contour_rate_sensitivity_grid"]
    assert len(grid["thresholds"]) * len(grid["tolerances_px"]) == grid["grid_cells"] == 9
    assert grid["boundary_policy"] == "reflect"
    assert grid["primary_cell"] == {"threshold": 0.15, "tolerance_px": 2}
    assert grid["legacy_key"] == "legacy_false_contour_rate_grid"


def test_candidate_inference_settings_match_frozen_protocol(candidate):
    addendum = candidate["inference_settings_addendum"]
    frozen_inference = candidate["frozen_inference_protocol"]
    assert addendum["device"] == frozen_inference["device"] == "cuda:0"
    assert addendum["precision"] == frozen_inference["precision"] == "float32"
    assert addendum["batch_size"] == frozen_inference["batch_size"] == 1
    assert addendum["sampler"] == frozen_inference["sampler"] == "DDIM"
    assert addendum["num_inference_steps"] == frozen_inference["num_inference_steps"] == 50
    assert addendum["eta"] == frozen_inference["eta"] == 0.0
    assert addendum["cuda_required"] is True
    assert addendum["cpu_fallback"].startswith("none")
    assert addendum["uncertainty"]["k"] == 5
    assert addendum["uncertainty"]["calibrated_predictive_uncertainty"] is False


def test_candidate_checklist_statuses_are_valid(candidate):
    allowed = {"COMPLETE", "BLOCKED", "REQUIRES EXPLICIT APPROVAL"}
    checklist = candidate["pretest_checklist"]
    assert checklist
    for item in checklist:
        assert item["status"] in allowed, item
        assert item["id"] and item["requirement"]
    approval = [i for i in checklist if i["status"] == "REQUIRES EXPLICIT APPROVAL"]
    assert {i["id"] for i in approval} >= {"C15", "C16"}


# ---------------------------------------------------------------------------
# Seed protocol
# ---------------------------------------------------------------------------
def _rows(patients=("<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"), slices=(4, 12), doses=("d10", "d25")):
    return [
        {"patient_id": p, "slice_index": s, "dose_condition": d}
        for p in patients for s in slices for d in doses
    ]


def test_seed_rank_is_lexicographic():
    rows = _rows()
    mapping = stable_sample_seed_map(rows)
    ordered = sorted(mapping, key=lambda k: (k[0], k[1], k[2]))
    assert [mapping[k] for k in ordered] == list(range(42, 42 + len(ordered)))


def test_seed_rank_is_input_order_invariant():
    rows = _rows()
    first = stable_sample_seed_map(rows)
    shuffled = list(rows)
    random.Random(7).shuffle(shuffled)
    assert stable_sample_seed_map(shuffled) == first


def test_seed_rank_is_subset_invariant_when_map_is_built_from_full_cohort():
    """Runner convention: build the map on all 100 rows, then select indices."""
    rows = _rows()
    full = stable_sample_seed_map(rows)
    for row in rows:
        key = (row["patient_id"], row["slice_index"], row["dose_condition"])
        assert full[key] == 42 + sorted(full).index(key)
    # Selecting from the full map does not renumber, unlike rebuilding on the subset.
    last = rows[-1]
    key_last = (last["patient_id"], last["slice_index"], last["dose_condition"])
    assert full[key_last] != 42
    subset_map = stable_sample_seed_map([last])
    assert subset_map[key_last] == 42  # documents the renumbering hazard


def test_seed_rank_matches_adapter_index_convention():
    rows = _rows()
    mapping = stable_sample_seed_map(rows)
    ordered = sorted(rows, key=lambda r: (r["patient_id"], r["slice_index"], r["dose_condition"]))
    for index, row in enumerate(ordered):
        key = (row["patient_id"], row["slice_index"], row["dose_condition"])
        assert mapping[key] == 42 + index


def test_uncertainty_replicate_seeds_are_unique():
    base = {42 + r for r in range(100)}
    assert len(base) == 100
    mapping = {(r, j): 42 + r + 1000 * j for r in range(100) for j in range(5)}
    assert len(set(mapping.values())) == 500
    assert 42 + 99 + 1000 * 4 == 4141
    # j=0 reproduces each sample's own base seed; j>=1 never collides with base seeds.
    high = {seed for (r, j), seed in mapping.items() if j >= 1}
    assert not (high & base)
    assert min(high) == 1042 and max(high) == 4141


def test_candidate_seed_constants_match_code(candidate):
    seed = candidate["evaluation_seed_protocol"]
    assert seed["baseline_seed"] == 42
    assert seed["inference_seed"] == "seed(key) = 42 + r(key)"
    assert "1000 * j" in seed["uncertainty_replicate_seed"]
    assert seed["training_seeds"] == [42, 43, 44]
    assert "equals r" in seed["rank_definition"]


# ---------------------------------------------------------------------------
# Aggregation and missing-data rules
# ---------------------------------------------------------------------------
def test_patient_balanced_summary_skips_missing_without_imputation():
    rows = [
        {"patient_id": "P1", "macro_dice": 0.6},
        {"patient_id": "P2", "macro_dice": None},
        {"patient_id": "P3", "macro_dice": 0.8},
    ]
    summary = patient_balanced_summary(rows)
    assert summary["n_patients_used"] == 2
    assert summary["n_patients_missing"] == 1
    assert summary["patient_balanced_mean"] == pytest.approx(0.7)
    assert summary["patient_values"] == [0.6, 0.8]


def test_paired_complete_case_reports_missing_patient():
    def row(arm, key, patient, value):
        return {"arm": arm, "sample_key": key, "patient_id": patient,
                "metric_value": value, "status": "ok"}

    records = [
        row("A", "P1|1|d10", "P1", 1.0),
        row("P2", "P1|1|d10", "P1", 0.5),
        row("A", "P2|2|d10", "P2", 2.0),
        # P2 has no valid comparator row -> excluded from the paired set.
    ]
    result = paired_complete_case(records, "A", "P2", planned_pairs=2,
                                  expected_patients=("P1", "P2"))
    assert result["n_pairs"] == 1
    assert result["complete_case"] is False
    assert result["pair_deviation"] == 1
    assert result["missing_patients"] == ("P2",)
    assert result["patient_diffs"] == {"P1": pytest.approx(0.5)}
    assert result["n_patient_clusters"] == 1
