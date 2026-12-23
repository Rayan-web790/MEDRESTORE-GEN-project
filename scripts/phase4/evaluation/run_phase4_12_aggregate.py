from __future__ import annotations
import os, sys, csv, json
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

OUT_DIR = "logs/phase4/phase4_12_test_restoration"
per_sample_path = os.path.join(OUT_DIR, "restoration_per_sample.csv")
rows = list(csv.DictReader(open(per_sample_path)))

# numeric metric columns only
exclude = {"sample_id","sample_key","patient_id","slice_index","dose_condition",
           "sample_seed","arm","dose_fraction","status","psnr_body_status",
           "psnr_global_status","outside_body_status","fcr_boundary_policy",
           "psnr_body_perfect"}
metrics_list = [k for k in rows[0].keys() if k not in exclude]
# also drop any column whose values are non-numeric in first row
def is_num(v):
    try:
        float(v); return True
    except (ValueError, TypeError):
        return False
metrics_list = [m for m in metrics_list if all(is_num(r.get(m)) or r.get(m) in ("", None) for r in rows[:5])]

from collections import defaultdict
patient_agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    patient_agg[r["arm"]][r["patient_id"]].append(r)

def mean_or_none(vals):
    vals = [v for v in vals if v not in ("", None)]
    if not vals: return None
    return float(np.mean([float(v) for v in vals]))

patient_summary = {}
for arm in sorted(patient_agg):
    p_means = {}
    for pid in sorted(patient_agg[arm]):
        rs = patient_agg[arm][pid]
        p_means[pid] = {}
        for m in metrics_list:
            p_means[pid][m] = mean_or_none([r.get(m) for r in rs])
        p_means[pid]["n_samples"] = len(rs)
    arm_mean = {}
    for m in metrics_list:
        vals = [p_means[pid][m] for pid in p_means if p_means[pid][m] is not None]
        arm_mean[m] = float(np.mean(vals)) if vals else None
        arm_mean[m + "_n_patients_finite"] = len(vals)
    patient_summary[arm] = {
        "per_patient": p_means,
        "patient_balanced_mean": arm_mean,
        "n_patients": len(p_means),
    }
with open(os.path.join(OUT_DIR, "patient_balanced_summary.json"), "w") as f:
    json.dump(patient_summary, f, indent=2, default=str)
print("patient agg done")

# per-dose
dose_summary = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in rows:
    dose_summary[r["arm"]][r["dose_condition"]][r["patient_id"]].append(r)
dose_out = {}
for arm in sorted(dose_summary):
    dose_out[arm] = {}
    for dc in sorted(dose_summary[arm]):
        rs_all = [r for pid in dose_summary[arm][dc] for r in dose_summary[arm][dc][pid]]
        sm = {}
        for m in metrics_list:
            sm[m] = mean_or_none([r.get(m) for r in rs_all])
        sm["n_samples"] = len(rs_all)
        dose_out[arm][dc] = sm
with open(os.path.join(OUT_DIR, "per_dose_summary.json"), "w") as f:
    json.dump(dose_out, f, indent=2, default=str)
print("dose done")

# FCR grid
fcr_keys = [k for k in rows[0].keys() if k.startswith("fcr_t")]
fcr_agg = {}
for arm in sorted(set(r["arm"] for r in rows)):
    fcr_agg[arm] = {}
    for k in fcr_keys:
        vals = [float(r[k]) for r in rows if r["arm"] == arm and r.get(k) not in ("", None)]
        fcr_agg[arm][k] = float(np.mean(vals)) if vals else None
with open(os.path.join(OUT_DIR, "fcr_grid_summary.json"), "w") as f:
    json.dump(fcr_agg, f, indent=2)
print("fcr done")

# also save metrics_list used
with open(os.path.join(OUT_DIR, "metrics_list.json"), "w") as f:
    json.dump(metrics_list, f, indent=2)
print("metrics:", metrics_list)