"""
MedRestore Gen - Phase 4.11.3 explicit checkpoint registry.

No checkpoint is discovered by globbing or by choosing whichever file exists.
Every path and SHA-256 is reviewed and fixed here. Hash verification opens
checkpoint files only; it never opens test data.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

RESTORATION_CHECKPOINTS = {
    "A": {
        "path": "checkpoints/phase4/model_a/checkpoint_step_12500.pt",
        "sha256": "f809de3bcb90bace801d2dc36de2b144983c79e222861f239e35e22911512b83",
    },
    "C_lambda_0.05": {
        "path": "checkpoints/phase4/model_c_lambda_0.05/checkpoint_step_12500.pt",
        "sha256": "fd66932ae7ae597fb5bf4f889f55aa9aec021f2559878e037c5d2c33f1bc26c8",
    },
    "C_lambda_0.10": {
        "path": "checkpoints/phase4/model_c/checkpoint_step_12500.pt",
        "sha256": "90fab8330d4312ed2fa982ea2299b38e6f6bf0e85c3f3ed653d9fe7c0f810c91",
    },
    "P2": {
        "path": "checkpoints/phase4/baseline_p2/checkpoint_step_12500.pt",
        "sha256": "3ec883e0201907dd66fa01a5903a56b79ba226be13e4173e58ecb39b5357a339",
    },
}

DOWNSTREAM_CONDITIONS = (
    "real_only",
    "real_classical",
    "synth_0.5x_lambda_0.00",
    "synth_0.5x_lambda_0.05",
    "synth_1.0x_lambda_0.00",
    "synth_1.0x_lambda_0.05",
)
DOWNSTREAM_SEEDS = (42, 43, 44)

_DOWNSTREAM_SHA = {
    ("real_classical", 42): "23bd2c550bea97f287018de726c4364065fdbefee5af64e6288cb435baae9064",
    ("real_classical", 43): "f2132d719aef92e0a4e56dee1f55223a30dbf23020a6435ed2e4cb05a71d6cfe",
    ("real_classical", 44): "427b11667a950bc74127f277af0a70bfe847980583b680b7b8364c80efdbf3ac",
    ("real_only", 42): "c54be3254da08e624420d796b96416691a9d31bd14c623b3b6b2b58f4c2ac64a",
    ("real_only", 43): "f8139f9462fcfb4827c89a58cc6c752804b037354318856c36c837f321d53247",
    ("real_only", 44): "ef6fe387996addec556e9205630e3e9fdc9eeaaa2e2bffe2324cd22b1530d897",
    ("synth_0.5x_lambda_0.00", 42): "e23df122562944503f5882277a02a64fe3e90ae8bacb94a2d305940e473ec921",
    ("synth_0.5x_lambda_0.00", 43): "0c88e428a976c3893cc399064740ee635220d73fee26ccb7673796a3f48e1b12",
    ("synth_0.5x_lambda_0.00", 44): "c4a01fdc7b683234fc542fccebff11f739b0d0a8c0a70c8516ddcb2969c57da3",
    ("synth_0.5x_lambda_0.05", 42): "a1740ef74141decd9c4f74f3c5ca582dd42293e456b22cd8d05ee4f6b21befa4",
    ("synth_0.5x_lambda_0.05", 43): "2c0a27a3034d43bd7cfc079f3bce5fc50afae0a53d823a63aff98069ba4af354",
    ("synth_0.5x_lambda_0.05", 44): "05f7d8518a7ae52fa44e4ae85ae5aae22849ac44dc32bad370ade4eb5aa1dab5",
    ("synth_1.0x_lambda_0.00", 42): "f8e474bd4a9b67edba2e5592a62e078ad92122e714ea219004280efb9ae4b752",
    ("synth_1.0x_lambda_0.00", 43): "ddd842bbc3fb06e83bd5fc9de1bdbdfd0212357b3b3b39d8d25b8e6e6b00e5e5",
    ("synth_1.0x_lambda_0.00", 44): "f5b2205d29b77061e00a0da79c28a389a2f444fe643ac926bfdaccf511c1c7de",
    ("synth_1.0x_lambda_0.05", 42): "99302599d32abeaf1c37ef084220fcdc35331c42d49eefcc2bb0704217710ec0",
    ("synth_1.0x_lambda_0.05", 43): "e34fe6d923b08bc5926ed8ffadce8a883b18504bafcad868f3da014dc8b689c4",
    ("synth_1.0x_lambda_0.05", 44): "6e23fb281831687149a88774906604b580854188c099019d688340f5aadefe21",
}

DOWNSTREAM_CHECKPOINTS = {
    (condition, seed): {
        "path": "checkpoints/phase4/downstream/%s_seed%d/best_checkpoint.pt"
                % (condition, seed),
        "sha256": _DOWNSTREAM_SHA[(condition, seed)],
    }
    for condition in DOWNSTREAM_CONDITIONS
    for seed in DOWNSTREAM_SEEDS
}

# Restoration utility experiment: same checkpoint for every input arm.
RESTORATION_UTILITY_SEG_CHECKPOINT = ("real_only", 42)

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class RegistryError(ValueError):
    __test__ = False


def validate_registry(restoration: Optional[Mapping] = None,
                      downstream: Optional[Mapping] = None) -> None:
    restoration = restoration if restoration is not None else RESTORATION_CHECKPOINTS
    downstream = downstream if downstream is not None else DOWNSTREAM_CHECKPOINTS
    if set(restoration) != {"A", "C_lambda_0.05", "C_lambda_0.10", "P2"}:
        raise RegistryError("restoration registry must contain exactly A, C.05, C.10, P2")
    expected_keys = {(c, s) for c in DOWNSTREAM_CONDITIONS for s in DOWNSTREAM_SEEDS}
    if set(downstream) != expected_keys:
        raise RegistryError("downstream registry must contain exactly 6 conditions x 3 seeds")

    paths = []
    for label, entry in list(restoration.items()) + list(downstream.items()):
        path = entry.get("path")
        digest = entry.get("sha256")
        if not path or not digest:
            raise RegistryError("registry entry %s missing path or sha256" % (label,))
        if not _SHA_RE.match(str(digest)):
            raise RegistryError("registry entry %s has invalid sha256" % (label,))
        paths.append(path)
    if len(paths) != len(set(paths)):
        raise RegistryError("registry paths must be unique")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_registry_hashes(restoration: Optional[Mapping] = None,
                           downstream: Optional[Mapping] = None,
                           root: str = ".") -> list:
    """Return mismatches; empty list means all registered files match."""
    restoration = restoration if restoration is not None else RESTORATION_CHECKPOINTS
    downstream = downstream if downstream is not None else DOWNSTREAM_CHECKPOINTS
    validate_registry(restoration, downstream)
    mismatches = []
    for label, entry in list(restoration.items()) + list(downstream.items()):
        path = os.path.join(root, entry["path"])
        if not os.path.isfile(path):
            mismatches.append((label, "missing", entry["sha256"]))
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            mismatches.append((label, actual, entry["sha256"]))
    return mismatches


def restoration_entry(name: str) -> Mapping:
    if name not in RESTORATION_CHECKPOINTS:
        raise RegistryError("unknown restoration model %r" % (name,))
    return RESTORATION_CHECKPOINTS[name]


def downstream_entry(condition: str, seed: int) -> Mapping:
    key = (str(condition), int(seed))
    if key not in DOWNSTREAM_CHECKPOINTS:
        raise RegistryError("unknown downstream checkpoint %s" % (key,))
    return DOWNSTREAM_CHECKPOINTS[key]
