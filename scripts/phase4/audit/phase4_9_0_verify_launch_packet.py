"""Phase 4.9.0 - verify the manual launch packet without training.

Read-only. Builds the exact command line for each of the 18 condition x seed
runs, then verifies against the live protocol and the executor's own CLI parser:

  * condition and seed are valid and in the frozen set;
  * the protocol version and SHA-256 the executor will enforce;
  * every namespace is unique and matches the executor's run_paths();
  * every run is 5,000 steps x batch 8 = 40,000 presentations;
  * log and checkpoint destinations are distinct and namespaced;
  * each command requests real training authorisation and never a dry run;
  * a stale --generator_ckpt flag (present in earlier packets) is rejected.

No run_single, dry_run_checks or dataset load is invoked. Nothing is written.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("."))

from scripts.phase4.training import train_downstream_segmentation as tds  # noqa: E402

PYTHON = r".venv\Scripts\python.exe"
SCRIPT = r"scripts\phase4\training\train_downstream_segmentation.py"

# Recommended execution order: one condition's three seeds consecutively, so a
# condition can be aggregated before the next one starts.
ORDER = [
    ("real_only", 42), ("real_only", 43), ("real_only", 44),
    ("real_classical", 42), ("real_classical", 43), ("real_classical", 44),
    ("synth_0.5x_lambda_0.05", 42), ("synth_0.5x_lambda_0.05", 43),
    ("synth_0.5x_lambda_0.05", 44),
    ("synth_1.0x_lambda_0.05", 42), ("synth_1.0x_lambda_0.05", 43),
    ("synth_1.0x_lambda_0.05", 44),
    ("synth_0.5x_lambda_0.00", 42), ("synth_0.5x_lambda_0.00", 43),
    ("synth_0.5x_lambda_0.00", 44),
    ("synth_1.0x_lambda_0.00", 42), ("synth_1.0x_lambda_0.00", 43),
    ("synth_1.0x_lambda_0.00", 44),
]


def command_for(condition: str, seed: int) -> str:
    return (
        "%s %s --condition %s --seed %d --authorize-training "
        "--val_every 500 --log_every 50 --num_workers 0"
        % (PYTHON, SCRIPT, condition, seed)
    )


def argv_for(condition: str, seed: int) -> list:
    return [
        "--condition", condition, "--seed", str(seed), "--authorize-training",
        "--val_every", "500", "--log_every", "50", "--num_workers", "0",
    ]


def main() -> int:
    protocol = tds.load_protocol()
    config = tds.resolve_downstream_config(protocol)
    live_sha = tds.sha256_file(tds.PROTOCOL_PATH)
    parser = tds.build_parser()
    failures = []

    print("PHASE 4.9.0 - LAUNCH PACKET VERIFICATION (NO TRAINING)")
    print("=" * 100)
    print("protocol      : %s" % config["protocol_version"])
    print("protocol sha  : %s" % live_sha)
    print("pinned in code: %s" % tds.PROTOCOL_SHA256)
    print("runs          : %d = %d conditions x %d seeds"
          % (config["total_runs"], len(tds.CONDITION_NAMES),
             len(tds.PROTOCOL_SEEDS)))
    print("-" * 100)

    if config["protocol_version"] != "1.4.1-amended":
        failures.append("protocol version is not 1.4.1-amended")
    if live_sha != tds.PROTOCOL_SHA256:
        failures.append("live protocol hash does not match the executor pin")
    if len(ORDER) != 18 or len(set(ORDER)) != 18:
        failures.append("ORDER is not 18 distinct condition/seed pairs")
    if set(ORDER) != {(c, s) for c in tds.CONDITION_NAMES
                      for s in tds.PROTOCOL_SEEDS}:
        failures.append("ORDER does not cover the frozen condition x seed grid")

    print("%-3s %-26s %-8s %-7s %-10s %-18s %s"
          % ("#", "namespace", "cond", "seed", "steps", "presentations",
             "budget ok"))
    namespaces = []
    log_dirs = []
    ckpt_dirs = []
    for index, (condition, seed) in enumerate(ORDER, start=1):
        namespace = tds.run_namespace(condition, seed)
        paths = tds.run_paths(condition, seed)
        plan = tds.resolve_condition_plan(config, condition)
        args = parser.parse_args(argv_for(condition, seed))

        checks = {
            "seed_valid": seed in tds.PROTOCOL_SEEDS,
            "condition_valid": condition in tds.CONDITION_NAMES,
            "namespace_match": paths["namespace"] == namespace,
            "condition_match": args.condition == condition,
            "seed_match": args.seed == seed,
            "authorized": args.authorize_training is True,
            "not_dry": args.dry_run is False,
            "steps": config["optimizer_steps_per_run"] == 5000,
            "batch": config["batch_size"] == 8,
            "presentations": (config["optimizer_steps_per_run"]
                              * config["batch_size"]) == 40000,
            "budget_split": (plan["target_real"] + plan["target_aug"]) == 40000,
            "val_cadence": args.val_every == 500,
            "log_cadence": args.log_every == 50,
            "workers_deterministic": args.num_workers == 0,
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            failures.append("%s: %s" % (namespace, bad))

        command = command_for(condition, seed)
        if "--dry_run" in command:
            failures.append("%s carries --dry_run" % namespace)
        if "--generator_ckpt" in command:
            failures.append("%s still carries the removed --generator_ckpt" % namespace)
        if any(token in command for token in ("&&", "||", ";")):
            failures.append("%s chains commands" % namespace)
        if command.count("--authorize-training") != 1:
            failures.append("%s has an ambiguous authorisation flag" % namespace)

        namespaces.append(namespace)
        log_dirs.append(paths["log_dir"])
        ckpt_dirs.append(paths["ckpt_dir"])
        print("%-3d %-26s %-8s %-7d %-10d %-18s %s"
              % (index, namespace, plan["condition_id"], seed,
                 config["optimizer_steps_per_run"],
                 "%d+%d" % (plan["target_real"], plan["target_aug"]),
                 "PASS" if not bad else "FAIL"))

    print("-" * 100)
    if len(set(namespaces)) != 18:
        failures.append("namespaces are not 18 unique values")
    if len(set(log_dirs)) != 18:
        failures.append("log directories are not 18 unique values")
    if len(set(ckpt_dirs)) != 18:
        failures.append("checkpoint directories are not 18 unique values")
    if len(set(log_dirs) & set(ckpt_dirs)) != 0:
        failures.append("a log directory collides with a checkpoint directory")
    print("unique namespaces            : %d" % len(set(namespaces)))
    print("unique log directories       : %d" % len(set(log_dirs)))
    print("unique checkpoint directories: %d" % len(set(ckpt_dirs)))

    # A stale flag from the earlier packets must fail loudly, not be ignored.
    try:
        parser.parse_args(["--condition", "real_only", "--seed", "42",
                           "--generator_ckpt", "x.pt"])
    except SystemExit as exc:
        print("stale --generator_ckpt rejected: yes (argparse exit %s)" % exc.code)
        if exc.code == 0:
            failures.append("--generator_ckpt was accepted")
    else:
        failures.append("--generator_ckpt was silently accepted")

    # Pre-launch cleanliness: no completed run may already sit in a namespace.
    occupied = []
    for namespace in namespaces:
        for sub in (os.path.join(tds.LOG_ROOT, namespace),
                    os.path.join(tds.CKPT_ROOT, namespace)):
            if os.path.isdir(sub):
                for _root, _dirs, files in os.walk(sub):
                    if files:
                        occupied.append(sub)
                        break
    print("namespaces already holding files: %d" % len(occupied))
    for path in occupied:
        print("    %s" % path)

    print("=" * 100)
    print("FAILURES: %d" % len(failures))
    for failure in failures:
        print("  - %s" % failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
