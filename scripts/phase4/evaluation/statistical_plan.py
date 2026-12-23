"""
MedRestore Gen - Phase 4.11.3 statistical endpoint hierarchy.

The frozen protocol names three primary metrics but does not enumerate the five
pairwise contrasts. That is an unresolved ambiguity in the frozen document; the
set below is the proposed explicit resolution for v1.4.2, not a retroactive
change to the frozen protocol.

Co-primary metrics:
  * psnr_body_mse_db  (higher is better)
  * mae_body_hu       (lower is better)
  * contour_mae_sobel (lower is better)

Proposed five contrasts:
  1. A vs P2
  2. C lambda=.05 vs P2
  3. C lambda=.10 vs P2
  4. C lambda=.05 vs A
  5. C lambda=.10 vs C lambda=.05

Holm family: 5 contrasts x 3 co-primary metrics = 15 hypotheses.
The exact sign-flip minimum two-sided p is 0.0625 with five nonzero patient
differences; no confirmatory significance at alpha=.05 is attainable.
"""

from __future__ import annotations

CO_PRIMARY_METRICS = (
    {"name": "psnr_body_mse_db", "direction": "higher_is_better"},
    {"name": "mae_body_hu", "direction": "lower_is_better"},
    {"name": "contour_mae_sobel", "direction": "lower_is_better"},
)

PAIRWISE_CONTRASTS = (
    ("A", "P2"),
    ("C_lambda_0.05", "P2"),
    ("C_lambda_0.10", "P2"),
    ("C_lambda_0.05", "A"),
    ("C_lambda_0.10", "C_lambda_0.05"),
)

HOLM_FAMILY_SIZE = len(PAIRWISE_CONTRASTS) * len(CO_PRIMARY_METRICS)
SIGN_FLIP_MIN_P = 2.0 / 32.0
BOOTSTRAP_INTERVAL_LABEL = "exploratory patient-clustered bootstrap interval (N=5)"
UNIT_OF_ANALYSIS = "patient_id"
SLICE_INDEPENDENCE_WARNING = (
    "The 100 records are 50 slice locations x 2 dose conditions in 5 patients. "
    "Slices are repeated measurements, not independent patients."
)

PROTOCOL_AMBIGUITY = (
    "The frozen protocol lists primary metrics but does not define the five "
    "pairwise contrasts or the Holm family size. The proposed set above must be "
    "frozen in v1.4.2 before test access."
)


def hypothesis_family() -> list:
    return [
        {"contrast": contrast, "metric": metric["name"],
         "direction": metric["direction"]}
        for contrast in PAIRWISE_CONTRASTS
        for metric in CO_PRIMARY_METRICS
    ]


def holm_adjust(pvalues) -> list:
    """Holm step-down adjusted p-values, preserving input order.

    Adjustment cannot create significance; with the exact sign-flip test the
    smallest raw p is 0.0625.
    """
    vals = [float(p) for p in pvalues]
    m = len(vals)
    order = sorted(range(m), key=lambda i: vals[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * vals[idx]
        running = max(running, candidate)
        adjusted[idx] = min(1.0, running)
    return adjusted
