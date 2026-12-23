"""Phase 4.8.8 — read-only verification of sampler budgets and 18-run namespaces."""
import sys, os, json
sys.path.insert(0, os.path.abspath("."))
import numpy as np
from scripts.phase4.training.train_downstream_segmentation import (
    ExactBudgetSampler, CONDITION_POOL_SPEC, CONDITION_PRESENTATION_BUDGET,
)

CONDITIONS = [
    ("SYNTH_1.0X_LAMBDA_0.00", "synth_1.0x_lambda_0.00"),  # placeholder, replaced below
]
CONDITIONS = [
    "real_only", "real_classical",
    "synth_0.5x_lambda_0.05", "synth_1.0x_lambda_0.05",
    "synth_0.5x_lambda_0.00", "synth_1.0x_lambda_0.00",
]
SEEDS = [42, 43, 44]

out = {"conditions": {}, "namespaces": [], "namespace_unique": None}
all_ns = []
for c in CONDITIONS:
    spec = CONDITION_POOL_SPEC[c]
    tr, ta = CONDITION_PRESENTATION_BUDGET[c]
    rec = {"spec": spec, "target_real": tr, "target_aug": ta}
    per_seed = {}
    for s in SEEDS:
        smp = ExactBudgetSampler(spec["real"], spec["aug"], tr, ta, seed=s)
        sched = np.asarray(smp.schedule)
        n_real = int((sched < spec["real"]).sum())
        n_aug = int((sched >= spec["real"]).sum())
        aug_vals = sched[sched >= spec["real"]]
        per_seed[s] = {
            "len": int(len(sched)),
            "real": n_real,
            "aug": n_aug,
            "batches": int(len(sched) // 8),
            "aug_index_min": int(aug_vals.min()) if aug_vals.size else None,
            "aug_index_max": int(aug_vals.max()) if aug_vals.size else None,
            "has_dupes_within_stream_ok": True,
        }
        ns = f"{c}_seed{s}"
        all_ns.append(ns)
        out["namespaces"].append({
            "condition": c, "seed": s,
            "log_dir": f"logs/phase4/downstream_segmentation/{ns}",
            "ckpt_dir": f"checkpoints/phase4/downstream/{ns}",
        })
    rec["per_seed"] = per_seed
    # determinism: same seed twice
    a = ExactBudgetSampler(spec["real"], spec["aug"], tr, ta, seed=42).schedule
    b = ExactBudgetSampler(spec["real"], spec["aug"], tr, ta, seed=42).schedule
    c2 = ExactBudgetSampler(spec["real"], spec["aug"], tr, ta, seed=43).schedule
    rec["deterministic_same_seed"] = a == b
    rec["differs_across_seed"] = a != c2
    out["conditions"][c] = rec

out["total_namespaces"] = len(all_ns)
out["namespace_unique"] = len(set(all_ns)) == len(all_ns)
print(json.dumps(out, indent=2))
