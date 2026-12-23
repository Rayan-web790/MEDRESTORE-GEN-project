"""
MedRestore Gen - Phase 4.11.2 exact paired sign-flip analysis.

This is a pure analysis helper. It does not run inference and does not touch
any patient data. It accepts exactly five paired patient-level differences.

Two-sided exact sign-flip p-value:
    T_s = mean(s_i * d_i), s in {-1,+1}^5
    p = #{s : |T_s| >= |T_observed|} / 32

With five clusters and no ties, the minimum attainable two-sided p is 0.0625.
Zero differences are handled explicitly: they reduce the number of distinct
patterns and increase the minimum attainable p.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence, Tuple

import numpy as np

N_PATIENTS = 5
N_PATTERNS = 2 ** N_PATIENTS


@dataclass(frozen=True)
class SignFlipResult:
    observed_mean: float
    p_value: float
    min_attainable_p: float
    n_positive: int
    n_negative: int
    n_zero: int
    n_patterns: int
    observed_effects: Tuple[float, ...]
    definition: str


def exact_paired_sign_flip(differences: Sequence[float]) -> SignFlipResult:
    """Exact two-sided paired sign-flip test for exactly five patient effects."""
    d = np.asarray([float(x) for x in differences], dtype=np.float64)
    if d.shape != (N_PATIENTS,):
        raise ValueError("exactly five paired differences are required; got %s" % (d.shape,))
    if not np.all(np.isfinite(d)):
        raise ValueError("paired differences contain non-finite values")

    observed = float(np.mean(d))
    threshold = abs(observed) - 1e-12
    count = 0
    for signs in product((-1.0, 1.0), repeat=N_PATIENTS):
        t = float(np.mean(np.asarray(signs) * d))
        if abs(t) >= threshold:
            count += 1

    n_zero = int(np.sum(d == 0.0))
    if n_zero == N_PATIENTS:
        min_p = 1.0
    else:
        # All non-zero effects sharing one sign, with arbitrary signs on zeros.
        min_p = float((2 ** (n_zero + 1)) / N_PATTERNS)

    return SignFlipResult(
        observed_mean=observed,
        p_value=float(count) / float(N_PATTERNS),
        min_attainable_p=min_p,
        n_positive=int(np.sum(d > 0.0)),
        n_negative=int(np.sum(d < 0.0)),
        n_zero=n_zero,
        n_patterns=N_PATTERNS,
        observed_effects=tuple(float(x) for x in d),
        definition=(
            "exact two-sided paired sign-flip over 2^5 sign patterns; "
            "p is descriptive and cannot establish confirmatory significance "
            "with five clusters"
        ),
    )
