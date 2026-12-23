"""Phase 4.8.10 section 5 - final integrity and safety audit.

Read-only. Hashes the ten artefacts the brief names, compares each against its
recorded value, and reports any data file whose mtime is newer than the audit
window start. Nothing is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

EXPECTED = [
    # label, path, expected sha256 (None = expected absent), note
    ("original v1.3.0 protocol",
     "configs/phase4/frozen_evaluation_protocol_v1.3.0.json", None,
     "no standalone file exists in this working copy"),
    ("preserved v1.3.0-amended protocol",
     "configs/phase4/frozen_evaluation_protocol_v1.3.0-amended.json",
     "d47f5baf97f7641d1f54356d90075cb20e0852cbc99d77724f301148fa7ab600", ""),
    ("preserved v1.4.0-amended protocol",
     "configs/phase4/frozen_evaluation_protocol_v1.4.0-amended.json",
     "5778a71e241513a5a93daf372d25bbd928e41fd5eac2675b91dd35a7b96ea0f9", ""),
    ("new v1.4.1-amended protocol",
     "configs/phase4/frozen_evaluation_protocol.json",
     "74f637ac3f40a00fb269373549eae39cbe01280011e6d6d9f342ba6f7438b05e", ""),
    ("generator lambda=0.05 checkpoint",
     "checkpoints/phase4/model_c_lambda_0.05/checkpoint_step_12500.pt",
     "fd66932ae7ae597fb5bf4f889f55aa9aec021f2559878e037c5d2c33f1bc26c8", ""),
    ("generator lambda=0.00 checkpoint",
     "checkpoints/phase4/model_c_lambda_0.00/checkpoint_step_12500.pt",
     "216a1a9819c4b092e605df2fc2626d8b8e49e43d92ed875a429627649b088211", ""),
    ("patient split manifest",
     "datasets/manifests/patient_split.csv",
     "dcf5ac6717399c1ddcf148e2e5baa2ca622407a00759f4398253204c9f6ab787", ""),
    ("dataset manifest",
     "datasets/processed/phase4_multidose/dataset_manifest.csv",
     "ba41200fbb1fb49f293b9aa267f2901306debf0eae5413e3b095a4dcfea12cf8", ""),
    ("synthetic augmentation manifest",
     "datasets/manifests/synthetic_augmentation_manifest.csv",
     "722684f8fdc126feaa8c5a91a0d3c76d454a8853df6655ac5bb3a978452925e7", ""),
    ("390-identity subset manifest",
     "datasets/manifests/synthetic_0.5x_subset_390.csv",
     "6b56b7102ee67a78f027065ac5f73336ef700d6cbec4e80f152d93d13709807f", ""),
    ("synthetic source-label provenance manifest",
     "datasets/manifests/synthetic_source_label_provenance.csv",
     "30dd608f27572c1eafaaafbd8e82462169af5518d633fd65202d0b55464058b5", ""),
]


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    failures = 0
    print("PHASE 4.8.10 - SECTION 5 INTEGRITY AUDIT")
    print("=" * 78)
    for label, path, expected, note in EXPECTED:
        if not os.path.isfile(path):
            status = "ABSENT" if expected is None else "FAIL"
            if expected is not None:
                failures += 1
            print("%-42s %s" % (label, status))
            print("    path: %s" % path)
            if note:
                print("    note: %s" % note)
            continue
        actual = sha256_file(path)
        size = os.path.getsize(path)
        ok = expected is None or actual == expected
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print("%-42s %s" % (label, status))
        print("    path: %s" % path)
        print("    sha256: %s" % actual)
        print("    bytes: %d" % size)
        if expected is not None and actual != expected:
            print("    EXPECTED: %s" % expected)

    # Protocol-declared manifests must still agree with the live protocol.
    protocol = json.load(open("configs/phase4/frozen_evaluation_protocol.json",
                              encoding="utf-8"))
    print("-" * 78)
    print("protocol_version: %s" % protocol["protocol_version"])
    print("amendment_history entries: %d"
          % len(protocol.get("amendment_history", [])))
    for key, spec in protocol.get("authoritative_manifests", {}).items():
        path = str(spec.get("path", "")).replace("\\", "/")
        expected = spec.get("sha256")
        if not path or not expected or not os.path.isfile(path):
            print("%-42s UNRESOLVED (missing path)" % ("declared: " + key))
            continue
        ok = sha256_file(path) == expected
        if not ok:
            failures += 1
        print("%-42s %s" % ("declared: " + key, "PASS" if ok else "FAIL"))

    # Data files must not have been touched during this audit session.
    print("-" * 78)
    cutoff = time.time() - 6 * 3600
    touched = []
    for root, _dirs, files in os.walk("datasets"):
        for name in files:
            full = os.path.join(root, name)
            if os.path.getmtime(full) > cutoff:
                touched.append(full)
    print("dataset files modified in the last 6 hours: %d" % len(touched))
    for path in touched[:20]:
        print("    %s" % path)

    print("=" * 78)
    print("FAILURES: %d" % failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
