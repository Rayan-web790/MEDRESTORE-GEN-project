"""Generate consolidated deliverables for the sprint."""
from __future__ import annotations
import os, sys, json, hashlib, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
os.chdir(ROOT)
OUT = "experiments/results_sprint_2026"
REP = "reports/results_sprint_2026"

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda: f.read(8192), b""): h.update(c)
    return h.hexdigest()

# consolidated patient-level results
val = pd.read_csv(f"{OUT}/fold1_50slice_validation/fold1_val_per_patient.csv")
test = pd.read_csv(f"{OUT}/fold1_test_evaluation/fold1_test_per_patient.csv")
val["split"]="validation"; test["split"]="test"
combined = pd.concat([val,test], ignore_index=True)
# keep selected arms only
sel_labels = {"NLM":"nlm","P2":"p2_step_3125","P2+Sobel":"sobel_step_3125","RED-CNN":"redcnn_step_9375"}
combined = combined[combined["checkpoint_label"].isin(sel_labels.values())].copy()
combined.to_csv(f"{OUT}/consolidated_patient_level_results.csv", index=False)

# checkpoint manifest
ckpt_rows = []
for arm, path in [("P2","experiments/cv_2026/fold_1/p2/checkpoint_step_3125.pt"),
                  ("P2+Sobel","experiments/cv_2026/fold_1/p2_sobel/checkpoint_step_3125.pt"),
                  ("RED-CNN","experiments/cv_2026/fold_1/redcnn/checkpoints/checkpoint_step_9375.pt")]:
    ckpt_rows.append({"arm":arm,"path":path,"sha256":sha(path)})
pd.DataFrame(ckpt_rows).to_csv(f"{OUT}/checkpoint_hash_manifest.csv", index=False)

# experiment execution register
reg = [
 {"workstream":"WS1","name":"Fold1 50-slice validation eval","status":"completed","outputs":"fold1_50slice_validation/"},
 {"workstream":"WS1","name":"Fold1 held-out test eval (once)","status":"completed","outputs":"fold1_test_evaluation/"},
 {"workstream":"WS2","name":"NPS radial analysis","status":"completed","outputs":"workstream2_nps/"},
 {"workstream":"WS3","name":"Five-fold baselines","status":"not started","outputs":"N/A (only fold 1 available)"},
 {"workstream":"WS4","name":"Outside-body HU discrepancy","status":"completed","outputs":"workstream4_outside_body/"},
 {"workstream":"WS5","name":"TotalSegmentator downstream","status":"not feasible","outputs":"TotalSegmentator not installed"},
 {"workstream":"WS6","name":"Diffusion models B/C pilot","status":"not started","outputs":"N/A"},
 {"workstream":"WS7","name":"FoundDiff/CoreDiff reference","status":"not feasible","outputs":"No code/weights available"},
 {"workstream":"WS8","name":"Final French v5 report","status":"completed","outputs":"reports/final_submission_fr/..._v5.pdf"},
]
pd.DataFrame(reg).to_csv(f"{OUT}/experiment_execution_register.csv", index=False)

# professor requirement completion matrix
mat = [
 {"requirement":"Five-fold patient-level evaluation","status":"partial","evidence":"Only fold 1 completed"},
 {"requirement":"Fast baseline comparisons (NLM/P2/P2+Sobel/RED-CNN)","status":"completed (fold 1)","evidence":"fold1_test_evaluation/"},
 {"requirement":"NPS analysis","status":"completed","evidence":"workstream2_nps/"},
 {"requirement":"Diffusion pilot","status":"not completed","evidence":"N/A"},
 {"requirement":"TotalSegmentator downstream","status":"not feasible","evidence":"not installed"},
 {"requirement":"Statistical testing across folds","status":"not completed","evidence":"single fold only"},
 {"requirement":"Data provenance and limitations","status":"completed","evidence":"v5 report"},
 {"requirement":"Checkpoint/hash manifests","status":"completed","evidence":"checkpoint_hash_manifest.csv"},
]
pd.DataFrame(mat).to_csv(f"{OUT}/professor_requirement_completion_matrix.csv", index=False)
print("done")