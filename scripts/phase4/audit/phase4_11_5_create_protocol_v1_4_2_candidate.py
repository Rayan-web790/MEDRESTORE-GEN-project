"""Phase 4.11.5 - create the v1.4.2-pretest-candidate protocol.

WHAT THIS DOES
  1. Reads the frozen protocol and asserts its SHA-256 is still the frozen value
     (74f637ac...38b05e). Aborts rather than amending an unexpected file.
  2. Writes a NEW file, configs/phase4/frozen_evaluation_protocol_v1.4.2-
     pretest-candidate.json, which copies every frozen section verbatim and adds
     the reconciliation sections enumerated in the Phase 4.11.5 brief.
  3. Records a single amendment_history entry whose previous_sha256 is the frozen
     protocol hash.
  4. Re-parses the written candidate and asserts that every frozen section is
     byte-identical to the frozen source once the declared added keys are removed.

WHAT THIS DOES NOT DO
  It does not modify, overwrite or re-freeze the frozen protocol. It does not set
  a frozen or test-authorized status. It does not read any test data.

Usage:  python scripts/phase4/audit/phase4_11_5_create_protocol_v1_4_2_candidate.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys

# Allow direct execution from the project root without an installed package.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

FROZEN_PATH = "configs/phase4/frozen_evaluation_protocol.json"
CANDIDATE_PATH = "configs/phase4/frozen_evaluation_protocol_v1.4.2-pretest-candidate.json"

FROZEN_SHA256 = "74f637ac3f40a00fb269373549eae39cbe01280011e6d6d9f342ba6f7438b05e"
PREVIOUS_VERSION = "1.4.1-amended"
NEW_VERSION = "1.4.2-pretest-candidate"
CREATED_UTC = "2026-11-20T09:00:00Z"

ADDED_KEYS = (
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


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def registry_digest(restoration, downstream) -> str:
    """Canonical digest of the checkpoint registry.

    Canonical form: JSON with sorted keys and separators (',', ':'), where
    restoration maps arm -> [path, sha256] and downstream maps
    "<condition>|<seed>" -> [path, sha256].
    """
    payload = {
        "restoration": {k: [v["path"], v["sha256"]] for k, v in sorted(restoration.items())},
        "downstream": {
            "%s|%d" % (k[0], k[1]): [v["path"], v["sha256"]]
            for k, v in sorted(downstream.items())
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_candidate(frozen: dict) -> dict:
    from scripts.phase4.evaluation.checkpoint_registry import (  # noqa: PLC0415
        DOWNSTREAM_CHECKPOINTS,
        DOWNSTREAM_CONDITIONS,
        DOWNSTREAM_SEEDS,
        RESTORATION_CHECKPOINTS,
    )
    from scripts.phase4.evaluation.segmentation_experiment import RESTORATION_UTILITY_ARMS  # noqa: PLC0415

    candidate = copy.deepcopy(frozen)
    candidate["protocol_version"] = NEW_VERSION
    candidate["status"] = "CANDIDATE_NOT_FROZEN"

    candidate["candidate_metadata"] = {
        "status": "CANDIDATE_NOT_FROZEN",
        "frozen": False,
        "test_authorized": False,
        "requires_explicit_user_approval_before_freezing": True,
        "requires_explicit_user_approval_before_test_access": True,
        "supersedes_if_and_only_if_frozen": PREVIOUS_VERSION,
        "created_by": "phase4_11_5_protocol_reconciliation",
        "created_utc": CREATED_UTC,
        "frozen_predecessor_path": FROZEN_PATH,
        "frozen_predecessor_sha256": FROZEN_SHA256,
        "statement": (
            "This document is a candidate amendment. It is not frozen, it does not "
            "replace v1.4.1-amended, and it does not authorize any test access."
        ),
    }

    candidate["amendment_history"] = list(frozen["amendment_history"]) + [{
        "version": NEW_VERSION,
        "amendment_timestamp_utc": CREATED_UTC,
        "previous_version": PREVIOUS_VERSION,
        "previous_sha256": FROZEN_SHA256,
        "amended_by": "phase4_11_5_protocol_reconciliation",
        "status": "CANDIDATE_NOT_FROZEN",
        "reason": (
            "Phase 4.11.4 connected the evaluation code to the real validation "
            "cohort and reported several places where the frozen v1.4.1-amended "
            "text does not state what the implemented pipeline actually does: the "
            "corrected body-PSNR estimator and its statuses, the reflection-padded "
            "FCR grid, the unresolved seed-index convention, the five unenumerated "
            "pairwise contrasts and their Holm family, the distinction between the "
            "validation checkpoint-selection metric and the patient-balanced test "
            "estimand, timing and K=5 sampling-variability procedures, and the "
            "scope of the fixed-segmenter pseudo-label experiment. This candidate "
            "records those facts so they can be reviewed and frozen deliberately. "
            "It changes no checkpoint, split, manifest, metric threshold, training "
            "configuration, or data identity."
        ),
        "changes": [
            "Added corrected_restoration_metrics defining body-mask PSNR with perfect/empty statuses, body MAE/RMSE, global PSNR/SSIM, ssim_bgfilled, ssim_body_windowed, outside-body HU MAE/RMSE, and contour MAE, and the separate storage rule for corrected values.",
            "Added false_contour_rate_sensitivity_grid fixing reflection-padded Sobel boundaries and the 3x3 threshold/tolerance grid, with the legacy zero-padded grid retained under a distinct key.",
            "Added evaluation_cohort_and_test_isolation restating the frozen cohorts, the explicit manifest attachment and the prohibition on test access.",
            "Added evaluation_arms enumerating 4 restoration checkpoints plus NLM, the 18 downstream checkpoints, and the 6-arm fixed-segmenter restoration utility experiment.",
            "Added aggregation_and_missing_data fixing patient-level equal weighting, explicit failure rows, complete-case pairing and no imputation.",
            "Added checkpoint_registry_and_verification naming the registry source, counts, digest and per-load SHA-256 verification.",
            "Added evaluation_seed_protocol resolving the exact seed formula, index convention, baseline seed 42, subset invariance and the K=5 replicate offsets.",
            "Added inference_settings_addendum recording CUDA-only execution, FP32, batch size 1, DDIM 50 steps at eta=0, and the measurement protocol for timing and K=5 sampling variability.",
            "Added confirmatory_and_exploratory_statistics enumerating the five contrasts and all 15 hypotheses, and stating that the two-sided exact sign-flip p-value floor is 0.0625 with five patient clusters, so no confirmatory p<0.05 claim is possible.",
            "Added checkpoint_selection_vs_test_estimand separating the frozen validation selection metric from the patient-balanced test estimand.",
            "Added pseudo_label_task_scope limiting interpretation of the fixed-segmenter experiment to transfer on HU-threshold-derived pseudo-labels.",
            "Added output_isolation_and_safeguards and code_reconciliation_map.",
            "Added pretest_checklist with per-requirement status.",
            "Bumped protocol_version to 1.4.2-pretest-candidate and set status CANDIDATE_NOT_FROZEN. No frozen section was edited.",
        ],
        "freeze_note": "Not frozen. Requires explicit user approval to freeze.",
    }]

    candidate["corrected_restoration_metrics"] = {
        "replaces_estimator_note": (
            "The frozen protocol names psnr_body_db but does not define the estimator. "
            "Historical reports set non-body pixels to -1.0 before the MSE; that leaks "
            "background agreement into a body metric. Corrected values here are stored "
            "separately and never overwrite historical outputs."
        ),
        "data_range": 2.0,
        "body_mask_definition": "reference_hu > -900.0",
        "outside_body_mask_definition": "reference_hu <= -900.0",
        "normalization_to_hu": "((norm + 1) / 2) * 1500 + (-1000)",
        "metrics": {
            "psnr_body_mse_db": {
                "formula": "10 * log10(data_range^2 / MSE(pred, ref) restricted to body mask)",
                "direction": "higher_is_better",
                "statuses": ["ok", "perfect", "empty_body_mask"],
                "perfect_rule": "MSE == 0 within the body mask -> status 'perfect'; PSNR is not set to a synthetic finite cap",
                "empty_rule": "no body pixels -> status 'empty_body_mask'; no PSNR is invented",
            },
            "mae_body_hu": {"formula": "mean(|pred_hu - ref_hu|) within body mask", "direction": "lower_is_better"},
            "rmse_body_hu": {"formula": "sqrt(mean((pred_hu - ref_hu)^2)) within body mask", "direction": "lower_is_better"},
            "psnr_global_db": {"formula": "10 * log10(data_range^2 / MSE over the full slice)", "direction": "higher_is_better"},
            "ssim_global": {"formula": "SSIM over the full slice, data_range 2.0", "direction": "higher_is_better"},
            "ssim_body": {
                "status": "NOT DEFINED BY FROZEN PROTOCOL",
                "resolution": "superseded by the two explicit variants below; no value is reported under the ambiguous name",
            },
            "ssim_bgfilled": {
                "formula": "SSIM on the full slice with non-body pixels replaced by the reference background value",
                "direction": "higher_is_better",
            },
            "ssim_body_windowed": {
                "formula": "SSIM restricted to a window around the body mask; reported as optional",
                "direction": "higher_is_better",
                "optional": True,
            },
            "mae_outside_body_hu": {"formula": "mean(|pred_hu - ref_hu|) where reference_hu <= -900", "direction": "lower_is_better"},
            "rmse_outside_body_hu": {"formula": "sqrt(mean((pred_hu - ref_hu)^2)) where reference_hu <= -900", "direction": "lower_is_better"},
            "contour_mae_sobel": {"formula": "mean(|Sobel(pred) - Sobel(ref)|) with reflection-padded boundaries", "direction": "lower_is_better"},
        },
        "storage_rule": (
            "Corrected values are written only under the phase-specific corrected "
            "output directory (logs/phase4/phase4_11_4_validation_smoke/ and any "
            "later phase directory). Historical CSVs and reports are never rewritten, "
            "and corrected and legacy estimators are never merged into one table."
        ),
    }

    candidate["false_contour_rate_sensitivity_grid"] = {
        "definition": (
            "Fraction of predicted Sobel edge pixels (magnitude > threshold) that lie "
            "more than tolerance pixels away from any reference Sobel edge pixel "
            "(magnitude > threshold)."
        ),
        "boundary_policy": "reflect",
        "boundary_rationale": (
            "Zero padding creates a synthetic high-gradient frame at the slice border, "
            "which inflates both reference and predicted edge sets. Reflection padding "
            "removes that artefact."
        ),
        "thresholds": [0.10, 0.15, 0.20],
        "tolerances_px": [1, 2, 3],
        "grid_cells": 9,
        "primary_cell": {"threshold": 0.15, "tolerance_px": 2},
        "status": "EXPLORATORY_SECONDARY_ONLY",
        "legacy_key": "legacy_false_contour_rate_grid",
        "legacy_definition": (
            "The frozen protocol's zero-padded definition at threshold 0.15 and "
            "tolerance 2 px, retained for continuity with earlier reports and stored "
            "under a key that cannot be confused with the corrected grid."
        ),
        "reporting_rule": "Report the full 3x3 grid, never a single selected cell.",
    }

    candidate["evaluation_cohort_and_test_isolation"] = {
        "validation_patients": ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"],
        "test_patients": ["<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>", "<LOCAL_PATIENT_ID>"],
        "test_slice_inventory_is_metadata_only": True,
        "attachment_rule": (
            "Every evaluation dataset is constructed from the authoritative manifest "
            "with an explicit split and an explicit patient list, after verifying the "
            "manifest SHA-256. There is no split fallback, no globbing, no directory "
            "scan and no inference of split from file names."
        ),
        "test_access_rule": (
            "No test shard, tensor, pixel, label, DICOM or derived statistic may be "
            "opened until the user grants explicit test access in a separate phase. "
            "Test access is not granted by this document."
        ),
        "test_inventory": {
            "<LOCAL_PATIENT_ID>": [18, 55, 93, 131, 169, 207, 245, 283, 321, 359],
            "<LOCAL_PATIENT_ID>": [19, 58, 97, 136, 175, 215, 254, 293, 332, 372],
            "<LOCAL_PATIENT_ID>": [19, 57, 95, 133, 171, 210, 248, 286, 324, 363],
            "<LOCAL_PATIENT_ID>": [18, 54, 90, 126, 162, 199, 235, 271, 307, 344],
            "<LOCAL_PATIENT_ID>": [18, 54, 91, 127, 164, 200, 237, 273, 310, 347],
        },
        "inventory_note": "Recorded for isolation checks only; these indices were not used to load data in this phase.",
    }

    candidate["evaluation_arms"] = {
        "restoration": {
            "checkpoints": ["A", "C_lambda_0.05", "C_lambda_0.10", "P2"],
            "classical": ["NLM"],
            "total_arms": 5,
            "role": {
                "A": "unconditional diffusion baseline",
                "C_lambda_0.05": "primary generative candidate",
                "C_lambda_0.10": "nominal generative reference",
                "P2": "direct-regression pixel baseline",
                "NLM": "classical non-local-means denoiser",
            },
            "rule": "Fixed checkpoints only; no model selection, adaptation or early stopping on any evaluated split.",
        },
        "downstream_augmentation": {
            "conditions": list(DOWNSTREAM_CONDITIONS),
            "seeds": list(DOWNSTREAM_SEEDS),
            "checkpoints": len(DOWNSTREAM_CHECKPOINTS),
            "matrix": "6 conditions x 3 seeds = 18 frozen best checkpoints",
            "role": "Compares segmentation trained with real, classical and synthetic augmentation under the frozen downstream matrix.",
        },
        "restoration_utility": {
            "arms": list(RESTORATION_UTILITY_ARMS),
            "arm_label_note": "Arm labels are the experiment-matrix identifiers; reports display 'nlm' as NLM.",
            "segmenter": {"condition": "real_only", "seed": 42},
            "total_arms": 6,
            "rule": "One fixed segmenter for every arm; identical samples; never retrained or selected.",
        },
    }

    candidate["aggregation_and_missing_data"] = {
        "restoration": {
            "unit": "one sample = one (patient, slice, dose) row",
            "patient_aggregation": "per-patient mean of valid slice metrics, then equal-weight mean across patients",
            "failure_handling": "explicit row with status and failure_reason; never imputed or dropped silently",
        },
        "segmentation": {
            "confusion_accumulation": "per patient across all evaluated slices before any Dice/IoU computation",
            "patient_balanced_estimand": "equal-weight mean of per-patient macro Dice; slices are not resampled",
            "pooled_secondary": "separate cohort-summed confusion matrix, reported as a distinct quantity",
            "missing_patient_handling": "excluded and counted (n_patients_missing); no imputation; a fully failed arm reports null pooled values with n_patients=0",
            "absent_class_rule": "a class absent from both reference and prediction in a patient scores Dice 1.0 for that patient, matching the training-time convention",
        },
        "pairing": {
            "rule": "paired differences computed only on keys valid in both arms, then averaged within patient",
            "no_imputation": True,
            "reported": ["n_pairs", "planned_pairs", "pair_deviation", "missing_patients", "n_patient_clusters"],
        },
    }

    candidate["checkpoint_registry_and_verification"] = {
        "source": "scripts/phase4/evaluation/checkpoint_registry.py",
        "no_discovery": "No checkpoint is found by globbing, by directory listing or by picking whichever file exists.",
        "restoration_checkpoints": len(RESTORATION_CHECKPOINTS),
        "downstream_checkpoints": len(DOWNSTREAM_CHECKPOINTS),
        "total": len(RESTORATION_CHECKPOINTS) + len(DOWNSTREAM_CHECKPOINTS),
        "sha256_algorithm": "SHA-256 over the raw checkpoint file bytes",
        "verification": {
            "when": "before every load, and once per phase as a full registry sweep",
            "on_mismatch": "fail closed with a ModelAdapterError; no fallback checkpoint is tried",
            "on_missing_file": "fail closed; no substitution",
        },
        "registry_digest_sha256": registry_digest(RESTORATION_CHECKPOINTS, DOWNSTREAM_CHECKPOINTS),
        "registry_digest_canonicalization": (
            "sha256 of JSON with sort_keys=True and separators=(',',':') over "
            "{'restoration': {arm: [path, sha256]}, 'downstream': {'<condition>|<seed>': [path, sha256]}}"
        ),
    }

    candidate["evaluation_seed_protocol"] = {
        "key": "composite key (patient_id, slice_index, dose_condition)",
        "rank_definition": (
            "r(key) is the 0-based position of key in the lexicographic sort of the "
            "unique composite keys of the evaluated split, ordered by patient_id, then "
            "numeric slice_index, then dose_condition string. The manifest adapter sorts "
            "records with exactly this key, so adapter index i equals r for the frozen "
            "cohort."
        ),
        "baseline_seed": 42,
        "inference_seed": "seed(key) = 42 + r(key)",
        "subset_invariance": (
            "r is defined over the FULL sorted key set of the evaluated split. Callers "
            "must build the seed map from the complete adapter record list and then "
            "select the rows to evaluate; building the map from a subset would "
            "renumber it. The runners follow this rule: they build the map from "
            "adapter.records (all 100 validation rows) before applying sample_indices."
        ),
        "uncertainty_replicate_seed": "seed(key, j) = 42 + r(key) + 1000 * j for j = 0..K-1, K = 5",
        "uncertainty_collision_check": (
            "j=0 reproduces the sample's own inference seed by design. For j>=1 the "
            "seeds lie in [1042, 4141] and cannot collide with any base seed in "
            "[42, 141] or with another (sample, replicate) pair, because 1000 exceeds "
            "the 100-point base range."
        ),
        "timing_seed": 42,
        "training_seeds": [42, 43, 44],
        "training_seed_scope": "downstream training seeds are registry constants and are independent of r",
        "device_seeding": "torch.manual_seed(seed) and torch.cuda.manual_seed_all(seed) before each call; deterministic DDIM with eta=0",
        "resolved_ambiguity": (
            "Phase 4.11.4 observed that the uncertainty path used 42 + sample_index "
            "while restoration used the key-ranked map. Because the adapter sorts "
            "records with the same key and index i equals r over the full cohort, these "
            "are the same number. v1.4.2 states the rank form as normative and the "
            "index form as equivalent shorthand, valid only when the index is the "
            "full-cohort adapter index."
        ),
    }

    candidate["inference_settings_addendum"] = {
        "device": "cuda:0",
        "cuda_required": True,
        "cpu_fallback": "none; absence of CUDA is a hard failure",
        "precision": "float32",
        "batch_size": 1,
        "sampler": "DDIM",
        "num_inference_steps": 50,
        "num_timesteps": 1000,
        "eta": 0.0,
        "timing": {
            "scope": "model-only inference latency; data loading and metrics excluded",
            "warmup_calls": 3,
            "measured_calls": 5,
            "synchronization": "torch.cuda.synchronize before and after each measured GPU call",
            "reported": ["median_sec", "iqr_sec", "mean_sec", "sd_sec"],
            "nlm": "timed separately on CPU single-thread; never compared directly with GPU latency",
        },
        "uncertainty": {
            "model": "C_lambda_0.05",
            "k": 5,
            "outputs": ["mean map", "pixelwise SD map with ddof=1", "std_mean"],
            "terminology": "stochastic sampling variability under initial-latent perturbation",
            "calibrated_predictive_uncertainty": False,
            "interpretation_limit": "measures sampler variability only; it is not an error bar on restoration quality",
        },
    }

    hypotheses = []
    contrasts = [
        ("A", "P2"),
        ("C_lambda_0.05", "P2"),
        ("C_lambda_0.10", "P2"),
        ("C_lambda_0.05", "A"),
        ("C_lambda_0.10", "C_lambda_0.05"),
    ]
    metrics = [
        ("psnr_body_mse_db", "higher_is_better"),
        ("mae_body_hu", "lower_is_better"),
        ("contour_mae_sobel", "lower_is_better"),
    ]
    for candidate_arm, comparator_arm in contrasts:
        for metric, direction in metrics:
            hypotheses.append({
                "candidate": candidate_arm,
                "comparator": comparator_arm,
                "metric": metric,
                "direction": direction,
                "effect": "mean patient-level difference, candidate minus comparator",
            })

    candidate["confirmatory_and_exploratory_statistics"] = {
        "co_primary_metrics": [m for m, _ in metrics],
        "contrasts": [
            {"candidate": c, "comparator": k} for c, k in contrasts
        ],
        "hypothesis_family_size": len(hypotheses),
        "hypotheses": hypotheses,
        "patient_level_unit": "patient_id",
        "principal_reporting_quantities": [
            "the five per-patient effects for every contrast and metric",
            "the equal-weight mean patient effect and its sample SD",
            "an exploratory 95% patient-clustered percentile bootstrap interval (1000 replicates, resampling patients)",
        ],
        "test": {
            "name": "exact two-sided paired sign-flip",
            "patterns": 32,
            "definition": "T_s = mean(s_i * d_i) over s in {-1,+1}^5; p = #{|T_s| >= |T_obs|} / 32",
            "minimum_attainable_p": 0.0625,
            "minimum_attainable_p_derivation": (
                "The smallest nonzero two-sided p occurs when the observed mean equals "
                "its maximum and only the all-+1 and all--1 patterns reach it: "
                "2/32 = 0.0625. With any zero or tied effect the floor is larger."
            ),
            "zeros_rule": "zero differences reduce the distinct pattern count and raise the floor",
            "interpretation": (
                "With five patient clusters no confirmatory p<0.05 claim is attainable. "
                "The sign-flip p-value is descriptive and must never be reported as "
                "statistically significant at alpha=0.05."
            ),
        },
        "multiplicity": {
            "method": "Holm step-down over the 15 metric-by-contrast hypotheses",
            "status": "EXPLORATORY",
            "statement": (
                "Holm adjustment is applied for descriptive ranking only. Because the "
                "raw floor is 0.0625, no adjusted value can support a confirmatory "
                "claim; adjusted p-values are labelled exploratory and are never "
                "described as significant."
            ),
            "distinction": (
                "Confirmatory inference is not attempted in this evaluation. Any number "
                "of exploratory intervals or adjusted p-values does not create "
                "confirmatory evidence."
            ),
        },
        "bootstrap": {
            "method": "patient-clustered percentile bootstrap",
            "replicates": 1000,
            "level": 0.95,
            "resampling_unit": "patient",
            "label": "exploratory patient-clustered bootstrap interval (N=5)",
            "warning": "with five clusters the interval is wide and unstable; its width is the honest limit of the design",
        },
        "unit_of_analysis_warning": (
            "Records are slices x doses within patients. Slices are repeated "
            "measurements, not independent observations; all uncertainty statements "
            "cluster on patient."
        ),
        "reporting_language_rules": [
            "never write 'significant', 'confirmed' or 'p < 0.05'",
            "always report the five patient effects alongside any summary",
            "always label intervals and adjusted p-values exploratory",
        ],
    }

    candidate["checkpoint_selection_vs_test_estimand"] = {
        "checkpoint_selection": {
            "split": "val",
            "metric": "mean_dice_macro",
            "computation": (
                "mean of the four per-class Dice values computed from the summed "
                "confusion matrix over the whole real-only validation cohort; "
                "pixel-weighted across slices, not patient-balanced"
            ),
            "role": "selects best_checkpoint.pt inside each condition x seed training run",
            "test_data_used": False,
            "direction": "maximize",
            "tie_break": "earliest_step_wins",
            "recorded_alongside": "patient_mean_dice_macro and its patient-clustered bootstrap interval, stored but not used for selection",
        },
        "test_estimand": {
            "split": "test",
            "metric": "patient_balanced_macro_dice",
            "computation": (
                "per-patient confusion matrix accumulated over that patient's evaluated "
                "test slices, per-patient macro Dice, then equal-weight mean across the "
                "five test patients"
            ),
            "role": "the reported effect for every downstream comparison",
            "relationship_to_selection": (
                "The selection metric and the test estimand are different functionals of "
                "the same underlying Dice. A checkpoint chosen by maximising the pooled "
                "validation metric is not guaranteed to maximise the patient-balanced "
                "test estimand. This is a stated limitation, not something the test "
                "analysis can correct."
            ),
        },
        "prohibition": "Selection never uses test data, and the test estimand never feeds back into selection.",
    }

    candidate["pseudo_label_task_scope"] = {
        "labels": "HU-threshold-derived four-class compartment pseudo-labels (air <= -900; low attenuation -900..-200; soft tissue -200..+200; bone > +200)",
        "no_expert_annotation": True,
        "what_it_measures": (
            "how well a frozen segmenter, trained once on real full-dose images, "
            "transfers to each restoration arm's output when the target is an "
            "algorithmically derived HU band map"
        ),
        "what_it_does_not_measure": [
            "clinical segmentation performance",
            "anatomical organ delineation",
            "radiologist agreement",
            "diagnostic utility",
        ],
        "additional_limit": (
            "The segmenter is trained on the same 39 training patients whose synthetic "
            "images appear in the augmentation arms, so this is an in-sample generator "
            "application and not a domain-generalisation result."
        ),
        "reporting_rule": "Describe results as pseudo-label transfer, never as segmentation accuracy in a clinical sense.",
    }

    candidate["output_isolation_and_safeguards"] = {
        "separate_directories": {
            "restoration": "logs/phase4/phase4_11_4_validation_smoke/",
            "downstream_segmentation": "logs/phase4/phase4_11_4_validation_smoke/segmentation_downstream/",
            "restoration_utility": "logs/phase4/phase4_11_4_validation_smoke/segmentation_utility/",
            "rule": "each experiment writes its own per-sample/per-patient CSV, per-condition CSV and summary JSON; directories are never shared",
        },
        "fail_closed": [
            "manifest SHA-256 mismatch aborts before any row is read",
            "requested split must match the shard's recorded split",
            "stored tensors must be float32 and in [-1,1]; no silent cast",
            "unknown dose condition or dose-fraction mismatch aborts",
            "checkpoint SHA-256 mismatch or missing file aborts before weight loading",
            "missing CUDA aborts when CUDA is required",
            "non-finite model output or metric input aborts",
            "a failed sample produces an explicit failure row, never a substituted value",
        ],
        "test_access_guards": [
            "validation-only constructor deletes any caller-supplied split or patient list",
            "test runner requires an explicit grant object and is not executed in this phase",
        ],
        "historical_immutability": "No historical CSV, report, checkpoint, manifest or split is rewritten by evaluation code.",
    }

    candidate["code_reconciliation_map"] = {
        "dataset_adapter": {
            "path": "scripts/phase4/evaluation/real_data_adapter.py",
            "symbols": ["ManifestDatasetAdapter", "validation_adapter"],
        },
        "model_adapter": {
            "path": "scripts/phase4/evaluation/model_adapters.py",
            "symbols": ["load_restoration_model", "run_restoration_model", "NLMAdapter",
                        "load_segmentation_model", "run_segmentation_model", "verify_all_registry_hashes"],
        },
        "metrics": {
            "path": "scripts/phase4/evaluation/metrics_corrected.py",
            "symbols": ["corrected_restoration_metrics", "psnr_body_mse_db",
                        "false_contour_rate_grid", "legacy_false_contour_rate_grid",
                        "outside_body_hu_metrics", "ssim_bgfilled", "ssim_body_windowed"],
        },
        "runner": {
            "path": "scripts/phase4/evaluation/validation_runner.py",
            "symbols": ["run_restoration_validation", "run_segmentation_validation",
                        "run_restoration_utility_validation", "measure_model_only_latency",
                        "measure_nlm_latency", "run_uncertainty_validation"],
        },
        "registry": {"path": "scripts/phase4/evaluation/checkpoint_registry.py",
                     "symbols": ["RESTORATION_CHECKPOINTS", "DOWNSTREAM_CHECKPOINTS",
                                 "RESTORATION_UTILITY_SEG_CHECKPOINT", "verify_registry_hashes"]},
        "statistics": {"path": "scripts/phase4/evaluation/statistical_plan.py",
                       "symbols": ["PAIRWISE_CONTRASTS", "CO_PRIMARY_METRICS",
                                   "HOLM_FAMILY_SIZE", "SIGN_FLIP_MIN_P", "hypothesis_family"]},
        "sign_flip": {"path": "scripts/phase4/evaluation/sign_flip.py",
                      "symbols": ["exact_paired_sign_flip"]},
        "paired_analysis": {"path": "scripts/phase4/evaluation/paired_analysis.py",
                            "symbols": ["paired_complete_case", "summarize_arm"]},
        "segmentation_experiment": {"path": "scripts/phase4/evaluation/segmentation_experiment.py",
                                    "symbols": ["downstream_matrix", "restoration_utility_matrix",
                                                "PSEUDO_LABEL_DISCLAIMER"]},
        "protocol_tests": {"path": "scripts/phase4/tests/test_protocol_v142_candidate.py",
                           "symbols": ["test_candidate_matches_statistical_plan",
                                       "test_seed_rank_is_subset_invariant"]},
    }

    candidate["pretest_checklist"] = [
        {"id": "C1", "requirement": "Corrected restoration metrics defined and implemented", "status": "COMPLETE"},
        {"id": "C2", "requirement": "Reflection-padded FCR grid with legacy grid preserved", "status": "COMPLETE"},
        {"id": "C3", "requirement": "Exact validation cohort and test inventory documented without access", "status": "COMPLETE"},
        {"id": "C4", "requirement": "Restoration, downstream and utility arms enumerated", "status": "COMPLETE"},
        {"id": "C5", "requirement": "Patient-level aggregation and missing-data rules fixed", "status": "COMPLETE"},
        {"id": "C6", "requirement": "Checkpoint registry and SHA-256 verification documented", "status": "COMPLETE"},
        {"id": "C7", "requirement": "Exact seed formula resolved and tested", "status": "COMPLETE"},
        {"id": "C8", "requirement": "Five contrasts and 15 hypotheses enumerated", "status": "COMPLETE"},
        {"id": "C9", "requirement": "Sign-flip p-value floor of 0.0625 stated with no p<0.05 claim", "status": "COMPLETE"},
        {"id": "C10", "requirement": "Selection metric vs patient-balanced test estimand separated", "status": "COMPLETE"},
        {"id": "C11", "requirement": "Pseudo-label experiment scope limited in writing", "status": "COMPLETE"},
        {"id": "C12", "requirement": "Corrected validation outputs isolated from historical results", "status": "COMPLETE"},
        {"id": "C13", "requirement": "Synthetic protocol and seed tests added and passing", "status": "COMPLETE"},
        {"id": "C14", "requirement": "Timing and K=5 variability protocols specified", "status": "COMPLETE"},
        {"id": "C15", "requirement": "Freeze v1.4.2-pretest-candidate", "status": "REQUIRES EXPLICIT APPROVAL"},
        {"id": "C16", "requirement": "Authorize test access and test execution", "status": "REQUIRES EXPLICIT APPROVAL"},
        {"id": "C17", "requirement": "Fix confirmatory inference at N=5 (floor 0.0625)", "status": "BLOCKED"},
        {"id": "C18", "requirement": "Run full 100-sample validation restoration pass", "status": "BLOCKED"},
    ]

    return candidate


def main() -> int:
    frozen_sha = sha256_file(FROZEN_PATH)
    if frozen_sha != FROZEN_SHA256:
        print("ABORT: frozen protocol SHA-256 changed: %s" % frozen_sha)
        return 1

    with open(FROZEN_PATH, "r", encoding="utf-8") as handle:
        frozen = json.load(handle)
    if frozen.get("protocol_version") != PREVIOUS_VERSION:
        print("ABORT: frozen protocol version is %r, expected %r"
              % (frozen.get("protocol_version"), PREVIOUS_VERSION))
        return 1

    candidate = build_candidate(frozen)
    with open(CANDIDATE_PATH, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(candidate, handle, indent=1)
        handle.write("\n")

    with open(CANDIDATE_PATH, "r", encoding="utf-8") as handle:
        written = json.load(handle)

    # Every frozen top-level section must survive unchanged.
    for key, value in frozen.items():
        if key in ("protocol_version", "status", "amendment_history"):
            continue
        if key not in written or written[key] != value:
            print("ABORT: frozen section %r was altered" % key)
            return 1
    if written["amendment_history"][:-1] != frozen["amendment_history"]:
        print("ABORT: prior amendment history was altered")
        return 1

    for key in ADDED_KEYS:
        if key not in written:
            print("ABORT: missing added section %r" % key)
            return 1

    print("frozen_sha256   ", frozen_sha)
    print("candidate_sha256", sha256_file(CANDIDATE_PATH))
    print("candidate_version", written["protocol_version"])
    print("candidate_status ", written["status"])
    print("added_sections   ", len(ADDED_KEYS))
    print("hypotheses       ", len(written["confirmatory_and_exploratory_statistics"]["hypotheses"]))
    print("registry_total   ", written["checkpoint_registry_and_verification"]["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
