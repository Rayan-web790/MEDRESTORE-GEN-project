"""
MedRestore Gen - Phase 4.11.2 test-access guards.

No function here opens a test shard. The guards are dependency-free checks used
by the proposed runners before any dataset iteration.

Access requires a separate grant file AND a matching environment token; a CLI
``--split test`` argument alone is never sufficient.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional, Sequence

import torch

from scripts.phase4.data.split_loader import get_split_patients

TEST_PATIENTS = get_split_patients("test", required=True)
VAL_PATIENTS = get_split_patients("val", required=True)
TRAIN_PATIENTS = get_split_patients("train", required=True)

GRANT_ENV_VAR = "MEDRESTORE_TEST_ACCESS_TOKEN"


class TestAccessError(RuntimeError):
    """Raised when a test-access safeguard fails."""

    __test__ = False


@dataclass(frozen=True)
class TestAccessGrant:
    __test__ = False

    authorization_id: str
    protocol_sha256: str
    dataset_manifest_sha256: str
    patient_ids: frozenset
    expires_utc: str
    token_sha256: str


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_sha256(path: str, expected: str, label: str = "file") -> str:
    if not os.path.isfile(path):
        raise TestAccessError("%s missing: %s" % (label, path))
    actual = sha256_file(path)
    if actual != expected:
        raise TestAccessError("%s SHA-256 mismatch: %s != %s" % (label, actual, expected))
    return actual


def verify_patient_rows(rows: Iterable[Mapping],
                        split: str,
                        allowed_patients: Sequence[str],
                        forbidden_patients: Sequence[str],
                        require_exact: bool = True) -> frozenset:
    """Verify split identity, whitelist, and forbidden-patient separation."""
    allowed = frozenset(str(p) for p in allowed_patients)
    forbidden = frozenset(str(p) for p in forbidden_patients)
    seen = set()
    for i, row in enumerate(rows):
        if str(row.get("split")) != str(split):
            raise TestAccessError("row %d split=%r, expected %r"
                                  % (i, row.get("split"), split))
        pid = str(row.get("patient_id"))
        if pid in forbidden:
            raise TestAccessError("row %d uses forbidden patient %s" % (i, pid))
        if pid not in allowed:
            raise TestAccessError("row %d patient %s is outside the whitelist" % (i, pid))
        seen.add(pid)

    if not seen:
        raise TestAccessError("no rows supplied")
    if require_exact and seen != allowed:
        raise TestAccessError("expected exactly patients %s; saw %s"
                              % (sorted(allowed), sorted(seen)))
    return frozenset(seen)


def assert_tensor_contract(tensor,
                           shape: Optional[Sequence[int]] = None,
                           dtype: torch.dtype = torch.float32,
                           value_min: float = -1.0,
                           value_max: float = 1.0,
                           name: str = "tensor") -> None:
    if not torch.is_tensor(tensor):
        raise TestAccessError("%s is not a torch tensor" % name)
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise TestAccessError("%s shape %s != %s" % (name, tuple(tensor.shape), tuple(shape)))
    if tensor.dtype != dtype:
        raise TestAccessError("%s dtype %s != %s" % (name, tensor.dtype, dtype))
    if not torch.isfinite(tensor).all():
        raise TestAccessError("%s contains non-finite values" % name)
    lo = float(tensor.min().item())
    hi = float(tensor.max().item())
    tol = 1e-6
    if lo < value_min - tol or hi > value_max + tol:
        raise TestAccessError("%s range [%g,%g] outside [%g,%g]"
                              % (name, lo, hi, value_min, value_max))


def _parse_utc(value: str) -> datetime:
    text = str(value).replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_test_grant(path: str,
                    expected_patients: Sequence[str] = tuple(TEST_PATIENTS),
                    env_token: Optional[str] = None,
                    now: Optional[datetime] = None) -> TestAccessGrant:
    """Load the two-factor grant: file + matching environment token."""
    token = env_token if env_token is not None else os.environ.get(GRANT_ENV_VAR)
    if not token:
        raise TestAccessError("missing %s; CLI flags alone cannot authorize test access"
                              % GRANT_ENV_VAR)
    if not os.path.isfile(path):
        raise TestAccessError("test-access grant missing: %s" % path)
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    required = ("authorization_id", "protocol_sha256", "dataset_manifest_sha256",
                "patient_ids", "expires_utc", "token_sha256")
    missing = [k for k in required if k not in raw]
    if missing:
        raise TestAccessError("grant missing fields: %s" % missing)

    token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(token_digest, str(raw["token_sha256"])):
        raise TestAccessError("grant token mismatch")

    current = now or datetime.now(timezone.utc)
    if _parse_utc(raw["expires_utc"]) <= current.astimezone(timezone.utc):
        raise TestAccessError("grant expired at %s" % raw["expires_utc"])

    patients = frozenset(str(p) for p in raw["patient_ids"])
    expected = frozenset(str(p) for p in expected_patients)
    if patients != expected:
        raise TestAccessError("grant patients %s != expected %s"
                              % (sorted(patients), sorted(expected)))

    return TestAccessGrant(
        authorization_id=str(raw["authorization_id"]),
        protocol_sha256=str(raw["protocol_sha256"]),
        dataset_manifest_sha256=str(raw["dataset_manifest_sha256"]),
        patient_ids=patients,
        expires_utc=str(raw["expires_utc"]),
        token_sha256=str(raw["token_sha256"]),
    )


def require_grant_matches(grant: TestAccessGrant,
                          protocol_sha256: str,
                          dataset_manifest_sha256: str) -> None:
    if grant.protocol_sha256 != protocol_sha256:
        raise TestAccessError("grant protocol hash does not match frozen protocol")
    if grant.dataset_manifest_sha256 != dataset_manifest_sha256:
        raise TestAccessError("grant manifest hash does not match dataset manifest")
