"""Phase 4.8.10 - create the additive v1.4.1-amended protocol.

WHAT THIS DOES
  1. Preserves the current frozen protocol byte-for-byte as
     configs/phase4/frozen_evaluation_protocol_v1.4.0-amended.json.
  2. Adds ONE new key, downstream_augmentation_matrix.checkpoint_selection, which
     records the checkpoint-selection rule the executor already implements
     (metric, direction, evaluation data, per-run scope, tie-break, invalid-metric
     handling, and how best/final checkpoints are recorded).
  3. Bumps protocol_version to 1.4.1-amended and appends one entry to
     amendment_history following the established convention.

WHAT THIS DOES NOT DO
  No budget, condition, seed, architecture, optimizer, loss, metric, threshold,
  split or data identity is touched. The edit is textual and is verified
  structurally: the script re-parses both files and asserts that the ONLY
  semantic differences are the two intended changes.

Usage:  python scripts/phase4/audit/phase4_8_10_create_protocol_v1_4_1.py
Idempotent-safe: re-running against an already-amended file is a no-op that
prints the current state and exits 0.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys

PROTOCOL_PATH = "configs/phase4/frozen_evaluation_protocol.json"
PRESERVED_PATH = "configs/phase4/frozen_evaluation_protocol_v1.4.0-amended.json"

PREVIOUS_VERSION = "1.4.0-amended"
PREVIOUS_SHA256 = "5778a71e241513a5a93daf372d25bbd928e41fd5eac2675b91dd35a7b96ea0f9"
NEW_VERSION = "1.4.1-amended"

AMENDMENT = {
    "version": NEW_VERSION,
    "amendment_timestamp_utc": "2026-11-19T15:26:52Z",
    "previous_version": PREVIOUS_VERSION,
    "previous_sha256": PREVIOUS_SHA256,
    "amended_by": "phase4_8_10_final_protocol_clarification",
    "reason": (
        "Phase 4.8.9 recorded one open protocol gap: downstream_augmentation_matrix "
        "names mean_dice_macro as the checkpoint-selection metric but never states "
        "the direction, the selection data, the scope, the tie-break, or what "
        "happens to an invalid validation pass. The Phase 4.8.10 brief required "
        "that ambiguity be resolved in writing. This amendment records the rule the "
        "Phase 4.8.9 executor already implements (maximise mean_dice_macro, selected "
        "independently within each condition x seed run on the frozen real-only "
        "validation cohort, strict improvement required so an exact tie keeps the "
        "earlier step, and an invalid validation pass fails the run). It therefore "
        "documents existing behaviour rather than changing it. No presentation "
        "budget, condition definition, seed, architecture, optimizer, learning rate, "
        "weight decay, loss, metric list, threshold definition, patient split or "
        "data identity is modified."
    ),
    "changes": [
        "Added downstream_augmentation_matrix.checkpoint_selection recording metric=mean_dice_macro, direction=maximize, evaluation_data (frozen real-only validation cohort, 100 pairs, N=5), scope=per_run, cadence, tie_break=earliest_step_wins, invalid_metric_handling, and the recording/distinction of best vs final checkpoints.",
        "Bumped protocol_version from 1.4.0-amended to 1.4.1-amended and appended this entry to amendment_history.",
    ],
    "clarification_only": True,
}

# The exact rule the executor implements. Kept here as the single textual source
# for the amendment; the executor validates the written protocol against it.
CHECKPOINT_SELECTION = {
    "metric": "mean_dice_macro",
    "direction": "maximize",
    "direction_rationale": (
        "Dice similarity increases with segmentation overlap, so a larger "
        "mean_dice_macro denotes a better checkpoint. Minimising it would select "
        "the worst model in the run."
    ),
    "evaluation_data": (
        "REAL_VALIDATION_IMAGES_ONLY (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID> - 100 "
        "slice/dose pairs, N=5 patient clusters), full resolution, no "
        "augmentation, identical cohort for every condition and seed. Synthetic, "
        "NLM-denoised and training images never contribute to selection."
    ),
    "scope": "per_run",
    "scope_statement": (
        "Selection is performed independently inside each condition x seed run "
        "against that run's own validation curve. No cross-run or cross-seed "
        "value contributes to checkpoint selection; cross-seed aggregation "
        "happens only after every run has finished, and only on the recorded "
        "best-checkpoint metrics."
    ),
    "cadence": "every 500 optimizer steps and at the final optimizer step (5000)",
    "tie_break": {
        "rule": "earliest_step_wins",
        "statement": (
            "A checkpoint replaces the current best only on strict improvement "
            "(metric > current best). On exact equality the earlier optimizer "
            "step is retained, so selection is deterministic and independent of "
            "evaluation order or floating-point summation order."
        ),
        "origin": (
            "Records the behaviour implemented in Phase 4.8.9; this amendment "
            "introduces no behavioural change."
        ),
    },
    "invalid_metric_handling": (
        "A validation pass that lacks any protocol metric, or that yields a "
        "non-finite value for any protocol metric, is a hard run failure "
        "(TrainingError, nonzero exit). Such a pass is never considered for "
        "selection, is never written as the best checkpoint, and cannot satisfy "
        "the final-step validation requirement. A run with no valid selection "
        "pass cannot be marked complete."
    ),
    "recording": {
        "best": (
            "best_checkpoint.pt, plus best_metrics.json (best_step, best_value, "
            "the full protocol metric set, per-patient mean/std, patient-clustered "
            "bootstrap CI) and run_manifest.json.best with the checkpoint SHA-256."
        ),
        "final": (
            "final_checkpoint.pt, always written at the final optimizer step and "
            "recorded separately in run_manifest.json.final with its SHA-256. The "
            "final checkpoint is NOT a fallback for a failed selection."
        ),
        "distinction": (
            "best_checkpoint.pt answers 'which step scored highest on "
            "mean_dice_macro'; final_checkpoint.pt answers 'what the model looks "
            "like after the full 40,000-presentation budget'. They coincide only "
            "when the last validation pass is also the best."
        ),
    },
}


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return handle.read()


def write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def semantic_diff(old: dict, new: dict) -> list:
    """Return a list of dotted key paths whose values differ."""
    diffs = []

    def walk(a, b, prefix):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                path = "%s.%s" % (prefix, key) if prefix else key
                if key not in a:
                    diffs.append("+ " + path)
                elif key not in b:
                    diffs.append("- " + path)
                else:
                    walk(a[key], b[key], path)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append("%s (length %d -> %d)" % (prefix, len(a), len(b)))
            else:
                for index, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, "%s[%d]" % (prefix, index))
        else:
            if a != b:
                diffs.append("%s (%r -> %r)" % (prefix, a, b))

    walk(old, new, "")
    return diffs


def main() -> int:
    if not os.path.isfile(PROTOCOL_PATH):
        raise SystemExit("Protocol not found: %s" % PROTOCOL_PATH)

    current_sha = sha256_file(PROTOCOL_PATH)
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as handle:
        current = json.load(handle)

    if current.get("protocol_version") == NEW_VERSION:
        print("already amended: %s sha256=%s" % (NEW_VERSION, current_sha))
        return 0

    if current_sha != PREVIOUS_SHA256:
        raise SystemExit(
            "Refusing to amend: %s is %s, expected the frozen %s (%s)"
            % (PROTOCOL_PATH, current_sha, PREVIOUS_VERSION, PREVIOUS_SHA256))
    if current.get("protocol_version") != PREVIOUS_VERSION:
        raise SystemExit("Unexpected protocol_version: %r"
                         % (current.get("protocol_version"),))

    # ---- 1. preserve the current file byte-for-byte -----------------------
    if os.path.isfile(PRESERVED_PATH):
        if sha256_file(PRESERVED_PATH) != PREVIOUS_SHA256:
            raise SystemExit("Preserved copy exists but does not match %s"
                             % PREVIOUS_SHA256)
        print("preserved copy already present: %s" % PRESERVED_PATH)
    else:
        with open(PROTOCOL_PATH, "rb") as source, open(PRESERVED_PATH, "wb") as dest:
            dest.write(source.read())
        preserved_sha = sha256_file(PRESERVED_PATH)
        if preserved_sha != PREVIOUS_SHA256:
            raise SystemExit("Preserved copy hash mismatch: %s" % preserved_sha)
        print("preserved %s -> %s (%s)" % (PREVIOUS_VERSION, PRESERVED_PATH,
                                           preserved_sha))

    # ---- 2. textual amendment (minimal byte diff) -------------------------
    text = read_text(PROTOCOL_PATH)

    version_anchor = '  "protocol_version": "%s",' % PREVIOUS_VERSION
    if text.count(version_anchor) != 1:
        raise SystemExit("Expected exactly one protocol_version anchor, found %d"
                         % text.count(version_anchor))

    results_anchor = ('    "results_reporting": "Mean \u00b1 std over 3 seeds per '
                      'condition"\n  }\n}')
    if text.count(results_anchor) != 1:
        raise SystemExit("Expected exactly one results_reporting anchor, found %d"
                         % text.count(results_anchor))

    history_anchor = (
        '      ]\n    }\n  ],\n  "status": "LOCKED_PRE_TEST",')
    if text.count(history_anchor) != 1:
        raise SystemExit("Expected exactly one amendment_history tail anchor, "
                         "found %d" % text.count(history_anchor))

    # The matrix body is indented by 4 spaces; dropping the outer brace of the
    # dumped object and adding 2 spaces to every remaining line lands the new
    # key at the same depth as "results_reporting".
    block = json.dumps({"checkpoint_selection": CHECKPOINT_SELECTION},
                       indent=2, ensure_ascii=True).splitlines()
    inner = "\n".join("  " + line for line in block[1:-1])

    history_block = "\n".join(
        "    " + line for line in
        json.dumps(AMENDMENT, indent=2, ensure_ascii=False).splitlines())

    text = text.replace(
        version_anchor,
        '  "protocol_version": "%s",' % NEW_VERSION)
    text = text.replace(
        results_anchor,
        '    "results_reporting": "Mean \u00b1 std over 3 seeds per condition",\n'
        + inner + "\n  }\n}")
    text = text.replace(
        history_anchor,
        '      ]\n    },\n' + history_block
        + '\n  ],\n  "status": "LOCKED_PRE_TEST",')

    write_text(PROTOCOL_PATH, text)

    # ---- 3. structural verification --------------------------------------
    with open(PROTOCOL_PATH, "r", encoding="utf-8") as handle:
        amended = json.load(handle)

    expected = copy.deepcopy(current)
    expected["protocol_version"] = NEW_VERSION
    expected.setdefault("amendment_history", []).append(AMENDMENT)
    expected["downstream_augmentation_matrix"]["checkpoint_selection"] = \
        CHECKPOINT_SELECTION

    diffs = semantic_diff(current, amended)
    allowed = {"protocol_version", "amendment_history",
               "downstream_augmentation_matrix.checkpoint_selection"}
    unexpected = [d for d in diffs
                  if d.lstrip("+-").split(" (")[0].strip() not in allowed]
    if unexpected:
        raise SystemExit("Unexpected semantic changes: %s" % unexpected)
    if amended != expected:
        raise SystemExit("Amended protocol does not match the intended structure")
    if amended["downstream_augmentation_matrix"]["checkpoint_selection"] != \
            CHECKPOINT_SELECTION:
        raise SystemExit("checkpoint_selection block was not written correctly")

    new_sha = sha256_file(PROTOCOL_PATH)
    print("amended %s -> %s" % (PREVIOUS_VERSION, NEW_VERSION))
    print("semantic diffs: %s" % diffs)
    print("version=%s" % amended["protocol_version"])
    print("bytes=%d" % os.path.getsize(PROTOCOL_PATH))
    print("sha256=%s" % new_sha)
    print("preserved_sha256=%s" % sha256_file(PRESERVED_PATH))
    return 0


if __name__ == "__main__":
    sys.exit(main())
