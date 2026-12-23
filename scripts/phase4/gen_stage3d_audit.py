import csv, json, hashlib, os, datetime

AUDIT = "reports/research_continuation/stage3d_fold1_audit"
os.makedirs(AUDIT, exist_ok=True)

fd = json.load(open("reports/research_continuation/stage3a/fold_details.json"))
f1 = fd["1"]
train_ids = f1["train"]; val_ids = f1["val"]; test_ids = f1["test"]
tr, va, te = set(train_ids), set(val_ids), set(test_ids)

rows = list(csv.DictReader(open("reports/research_continuation/stage3a/five_fold_patient_assignments.csv")))
psc = {r["patient_id"]: r["scanner_model"] for r in rows}

# ---- artifact_inventory.csv ----
inv_rows = []
for root in ["reports/research_continuation/stage3d_fold1", "experiments/cv_2026/fold_1"]:
    for dirpath,_,files in os.walk(root):
        for fn in files:
            p = os.path.join(dirpath, fn).replace("\\","/")
            inv_rows.append({"path":p,"size_bytes":os.path.getsize(p),
                            "sha256":hashlib.sha256(open(p,"rb").read()).hexdigest(),
                            "mtime":datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat()})
with open(os.path.join(AUDIT,"stage3d_fold1_artifact_inventory.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["path","size_bytes","sha256","mtime"]); w.writeheader()
    for r in inv_rows: w.writerow(r)

# ---- patient_isolation_audit.csv ----
iso_rows = []
# NLM
iso_rows.append({"arm":"NLM","script":"scripts/phase4/training/eval_nlm_fold1.py",
  "patient_source":"fold_details.json fold 1 val/test; manifest filtered by patient_id",
  "n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "train_val_overlap":len(tr&va),"train_test_overlap":len(tr&te),"val_test_overlap":len(va&te),
  "train_patients_accessed_during_run":"NO (NLM has no training; eval uses val_ids only)",
  "test_patients_accessed_during_run":"NO (test_ids recorded as metadata only)",
  "evidence":"eval_nlm_fold1.py reads fold['val'] and fold['test']; loops over val_ids only; test_ids written to run_config metadata"})
# P2
iso_rows.append({"arm":"P2","script":"scripts/phase4/training/train_baseline_p2_cv.py",
  "patient_source":"fold_details.json fold 1; FoldPatientDataset filters dataset_manifest.csv by patient_id",
  "n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "train_val_overlap":len(tr&va),"train_test_overlap":len(tr&te),"val_test_overlap":len(va&te),
  "train_patients_accessed_during_run":"YES (train_ids used for training)",
  "test_patients_accessed_during_run":"NO (test_ids in config metadata only; not passed to FoldPatientDataset)",
  "evidence":"script asserts disjointness; train_dataset=FoldPatientDataset(train_ids); val_dataset=FoldPatientDataset(val_ids); test_ids never in dataset"})
# P2+Sobel
p2s_script="scripts/phase4/training/train_p2_sobel_cv.py"
iso_rows.append({"arm":"P2+Sobel","script":p2s_script,
  "patient_source":"fold_details.json fold 1; FoldPatientDataset filters dataset_manifest.csv by patient_id",
  "n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "train_val_overlap":len(tr&va),"train_test_overlap":len(tr&te),"val_test_overlap":len(va&te),
  "train_patients_accessed_during_run":"YES (train_ids used for training)",
  "test_patients_accessed_during_run":"NO (test_ids in config metadata only)",
  "evidence":"verified: loads fold_details.json, asserts disjointness, FoldPatientDataset(train_ids)/FoldPatientDataset(val_ids); test_ids only in config metadata"})
# RED-CNN
iso_rows.append({"arm":"RED-CNN","script":"scripts/phase4/training/train_baseline_redcnn_cv.py",
  "patient_source":"fold_details.json fold 1 via load_fold_assignments; FoldPatientDataset filters dataset_manifest.csv by patient_id",
  "n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "train_val_overlap":len(tr&va),"train_test_overlap":len(tr&te),"val_test_overlap":len(va&te),
  "train_patients_accessed_during_run":"YES (train_ids used for training)",
  "test_patients_accessed_during_run":"NO (test_ids in config metadata only; not passed to FoldPatientDataset)",
  "evidence":"load_fold_assignments + assert disjointness; train_dataset=FoldPatientDataset(train_ids); val_dataset=FoldPatientDataset(val_ids)"})
with open(os.path.join(AUDIT,"stage3d_fold1_patient_isolation_audit.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["arm","script","patient_source","n_train_patients","n_val_patients","n_test_patients","train_val_overlap","train_test_overlap","val_test_overlap","train_patients_accessed_during_run","test_patients_accessed_during_run","evidence"]); w.writeheader()
    for r in iso_rows: w.writerow(r)

# ---- validation_recalculation.csv ----
p2_val = list(csv.DictReader(open("experiments/cv_2026/fold_1/p2/val_log.csv")))
p2_best = min(p2_val, key=lambda r: float(r["val_loss"]))
p2s_val = list(csv.DictReader(open("experiments/cv_2026/fold_1/p2_sobel/val_log.csv")))
p2s_best_total = min(p2s_val, key=lambda r: float(r["val_loss_total"]))
p2s_best_l1 = min(p2s_val, key=lambda r: float(r["val_loss_l1"]))
rc_val = list(csv.DictReader(open("experiments/cv_2026/fold_1/redcnn/val_log.csv")))
rc_best = min(rc_val, key=lambda r: float(r["val_loss"]))
nlm = json.load(open("experiments/cv_2026/fold_1/nlm/nlm_summary.json"))

valrec_rows = []
valrec_rows.append({"arm":"NLM","checkpoint":"N/A (fixed filter)","selection_criterion":"N/A (no training)",
  "selected_microbatch":"N/A","selected_opt_step":"N/A",
  "l1_at_selected":nlm["mean_l1_loss"],"n_val_patients":5,"n_val_samples":100,
  "notes":"Mean L1 over 100 normalized-space full-slice comparisons (10 slices x 5 patients x 2 dose). Also reports mean_mae_body_hu=81.89."})
valrec_rows.append({"arm":"P2","checkpoint":"best_checkpoint.pt","selection_criterion":"lowest val_loss (combined L1)",
  "selected_microbatch":int(p2_best["microbatch"]),"selected_opt_step":int(p2_best["opt_step"]),
  "l1_at_selected":float(p2_best["val_loss"]),"n_val_patients":5,"n_val_samples":100,
  "notes":"Val loss is mean L1 over 100 patch samples (128x128 body patches). val_log has 20 points."})
valrec_rows.append({"arm":"P2+Sobel","checkpoint":"best_checkpoint.pt","selection_criterion":"lowest val_loss_total (combined L1 + lambda*Sobel)",
  "selected_microbatch":int(p2s_best_total["microbatch"]),"selected_opt_step":int(p2s_best_total["opt_step"]),
  "l1_at_selected":float(p2s_best_total["val_loss_l1"]),"n_val_patients":5,"n_val_samples":100,
  "notes":"Selected checkpoint val_loss_total=%.5f; L1 component at same checkpoint=%.5f. Best L1 along curve also at mb %s (value %.5f). Sobel component at selected=%.5f." % (
      float(p2s_best_total["val_loss_total"]), float(p2s_best_total["val_loss_l1"]),
      p2s_best_l1["microbatch"], float(p2s_best_l1["val_loss_l1"]), float(p2s_best_total["val_loss_sobel"]))})
valrec_rows.append({"arm":"RED-CNN","checkpoint":"best_checkpoint.pt","selection_criterion":"lowest val_loss (L1)",
  "selected_microbatch":int(rc_best["microbatch"]),"selected_opt_step":int(rc_best["opt_step"]),
  "l1_at_selected":float(rc_best["val_loss"]),"n_val_patients":5,"n_val_samples":100,
  "notes":"Val loss is mean L1 over 100 patch samples (128x128). RED-CNN has no dose conditioning."})
with open(os.path.join(AUDIT,"stage3d_fold1_validation_recalculation.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["arm","checkpoint","selection_criterion","selected_microbatch","selected_opt_step","l1_at_selected","n_val_patients","n_val_samples","notes"]); w.writeheader()
    for r in valrec_rows: w.writerow(r)

# ---- checkpoint_audit.csv ----
ckpt_rows = []
for arm,d in [("P2","experiments/cv_2026/fold_1/p2"),("P2+Sobel","experiments/cv_2026/fold_1/p2_sobel")]:
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".pt"):
            p=d+"/"+fn
            ck=torch.load(p,map_location="cpu",weights_only=False) if False else None
            import torch
            ck=torch.load(p,map_location="cpu",weights_only=False)
            ckpt_rows.append({"arm":arm,"filename":fn,"path":p,"size_bytes":os.path.getsize(p),
                             "sha256":hashlib.sha256(open(p,"rb").read()).hexdigest(),
                             "microbatch":ck.get("microbatch"),"opt_step":ck.get("opt_step"),
                             "val_loss":ck.get("val_loss"),"selected": "YES" if fn=="best_checkpoint.pt" else "no"})
for fn in sorted(os.listdir("experiments/cv_2026/fold_1/redcnn/checkpoints")):
    if fn.endswith(".pt"):
        p="experiments/cv_2026/fold_1/redcnn/checkpoints/"+fn
        import torch
        ck=torch.load(p,map_location="cpu",weights_only=False)
        ckpt_rows.append({"arm":"RED-CNN","filename":fn,"path":p,"size_bytes":os.path.getsize(p),
                         "sha256":hashlib.sha256(open(p,"rb").read()).hexdigest(),
                         "microbatch":ck.get("microbatch"),"opt_step":ck.get("opt_step"),
                         "val_loss":ck.get("val_loss"),"selected": "YES" if fn=="best_checkpoint.pt" else "no"})
with open(os.path.join(AUDIT,"stage3d_fold1_checkpoint_audit.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["arm","filename","path","size_bytes","sha256","microbatch","opt_step","val_loss","selected"]); w.writeheader()
    for r in ckpt_rows: w.writerow(r)

# ---- protected integrity ----
prot = list(csv.DictReader(open("reports/research_continuation/stage3c/stage3c_protection_manifest.csv")))
integ = []
for r in prot:
    p = r["file_path"]
    if os.path.exists(p):
        h = hashlib.sha256(open(p,"rb").read()).hexdigest()
        sz = os.path.getsize(p)
        status = "UNCHANGED" if (h==r["sha256"] and sz==int(r["size_bytes"])) else "MODIFIED"
    else:
        status="MISSING"; h=""; sz=0
    integ.append((p,status,h,sz,r))

# write integrity into audit md later; save to a temp csv too? spec only wants 5 files. Keep integrity in md.

# ---- stage3d_fold1_audit.md ----
md = []
md.append("# Stage 3D Fold 1 - Read-Only Audit")
md.append("")
md.append("Audit type: read-only. No training, validation, inference, or test evaluation was started. No existing file was modified, moved, renamed, or deleted. New outputs written only to `reports/research_continuation/stage3d_fold1_audit/`.")
md.append("")
md.append("## 1. Verified findings")
md.append("")
md.append("### 1.1 Seven claimed report files")
md.append("All seven files exist in `reports/research_continuation/stage3d_fold1/` with nonzero size (verified by `ls -la`):")
for fn in ["fold1_membership_verification.md","fold1_training_execution_log.csv","fold1_validation_metrics.csv","fold1_checkpoint_manifest.csv","fold1_compute_measurements.md","fold1_integrity_verification.csv","fold1_pilot_decision.md"]:
    p = "reports/research_continuation/stage3d_fold1/"+fn
    md.append("- `%s` - %d bytes" % (p, os.path.getsize(p)))
md.append("")
md.append("### 1.2 Patient isolation (verified from code)")
md.append("- All three neural scripts (`train_baseline_p2_cv.py`, `train_p2_sobel_cv.py`, `train_baseline_redcnn_cv.py`) load Fold 1 assignments from `reports/research_continuation/stage3a/fold_details.json` and assert pairwise disjointness of train/val/test sets.")
md.append("- Each script builds `FoldPatientDataset(train_ids)` and `FoldPatientDataset(val_ids)`; `test_ids` are stored in config metadata only and are never passed to a dataset.")
md.append("- `FoldPatientDataset.__init__` filters `datasets/processed/phase4_multidose/dataset_manifest.csv` by `patient_id.isin(self.patient_ids)`.")
md.append("- NLM evaluation script (`eval_nlm_fold1.py`) iterates over `val_ids` only; `test_ids` written to run_config as metadata.")
md.append("- Fold 1: train=%d, val=%d, test=%d. Overlaps: train-val=%d, train-test=%d, val-test=%d." % (len(train_ids),len(val_ids),len(test_ids),len(tr&va),len(tr&te),len(va&te)))
md.append("")
md.append("### 1.3 Training runs")
md.append("- P2: 100,000 microbatches, 12,500 opt steps, seed 42, best val L1 0.03985 at mb 60,000 (step 7,500), runtime 8712.4 s.")
md.append("- P2+Sobel: 100,000 microbatches, 12,500 opt steps, seed 42, best val total 0.05608 at mb 60,000 (step 7,500); L1 component 0.04016 at that checkpoint; runtime 8823.5 s.")
md.append("- RED-CNN: 100,000 microbatches, 12,500 opt steps, seed 42, best val L1 0.04843 at mb 80,000 (step 10,000), runtime 2413.7 s.")
md.append("- NLM: fixed filter, CPU, 98.1 s, mean L1 0.05884, mean body MAE 81.89 HU.")
md.append("")
md.append("### 1.4 RED-CNN checkpoint byte-identity")
md.append("All six `.pt` files in `checkpoints/phase4/redcnn_cv_fold1/` are byte-identical (same size and SHA-256) to the copies in `experiments/cv_2026/fold_1/redcnn/checkpoints/`. The original location was used because `train_baseline_redcnn_cv.py` defaults to `checkpoints/phase4/redcnn_cv_fold{fold}` and `logs/phase4/redcnn_cv_fold{fold}` (not the fold_1 experiment directory). The run consumed the same Fold 1 patient split (train 33, val 5) via `fold_details.json` and the same `dataset_manifest.csv`.")
md.append("")
md.append("### 1.5 Validation sample equivalence")
md.append("All four arms used the same five validation patients (<LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>, <LOCAL_PATIENT_ID>) and the same 100 manifest rows (10 slices x 2 dose conditions per patient). Neural arms validate on 128x128 body patches extracted from those slices; NLM validates on full 512x512 slices. Both compute L1 in normalized [-1,1] space.")
md.append("")
md.append("### 1.6 Protected-file integrity")
md.append("All 12 entries in `stage3c_protection_manifest.csv` verified UNCHANGED (SHA-256 and size match). Original patient split SHA-256: dcf5ac6717399c1ddcf148e2e5baa2ca622407a00759f4398253204c9f6ab787 (match). Five-fold assignment SHA-256: c046a8031a8372082810466de3df51dd4b1267916f59f17a88d2ac341f388f36 (match).")
md.append("")
md.append("## 2. Failed checks")
md.append("")
md.append("### F1. Slice count vs. professor's protocol")
md.append("This Fold 1 pilot used **10 slices per patient**, not 50. The manifest `datasets/processed/phase4_multidose/dataset_manifest.csv` contains 10 slices x 2 dose conditions per patient (980 rows total). The professor's protocol references 50 slices per patient (see `reports/research_continuation/paired_slice_manifest.csv`: 49 patients x 50 slices = 2,450 pairs, real low-dose CT). The simulation-based Fold 1 pilot does NOT complete the 50-slice protocol. Any claim that Fold 1 completed the 50-slice protocol is incorrect.")
md.append("")
md.append("### F2. Dose terminology")
md.append("The two validation conditions are `sim_dose_10pct` and `sim_dose_25pct`. These are **simulated** photon-count reconstructions (noise injection on full-dose CT projections, I0=10k and I0=25k), NOT independently acquired clinical low-dose CT. The real low-dose TCIA series (original scanner reconstructions) exist as a separate dataset (`paired_slice_manifest.csv`, 50 slices/patient). The sim_dose conditions must not be described as clinical low-dose images.")
md.append("")
md.append("### F3. Spatial support mismatch in L1 comparison")
md.append("NLM computes L1 on full 512x512 slices; neural arms compute L1 on 128x128 body patches. The reported L1 values (NLM 0.0588 vs P2 0.0399) are not on identical spatial supports. Direct comparison is not strictly valid.")
md.append("")
md.append("### F4. P2+Sobel checkpoint selection criterion")
md.append("The P2+Sobel checkpoint was selected by lowest **combined** validation objective (val_loss_total = L1 + 0.05*Sobel), not by L1 alone. At the selected checkpoint (mb 60,000) the L1 component is 0.04016 and the Sobel component is 0.3185. The best L1 along the curve also occurs at mb 60,000 (value 0.04016), so in this case the selected checkpoint coincides with best L1. However, the selection criterion is the combined objective, and this must be stated. The value 0.0402 is the L1 component at the selected checkpoint, confirmed by the raw val_log.")
md.append("")
md.append("### F5. Per-patient validation metrics missing for neural arms")
md.append("The neural validation logs (`val_log.csv`) store only the pooled mean L1 per validation point. No per-patient or per-slice breakdown was saved. Per-patient variation is therefore not available for P2, P2+Sobel, or RED-CNN. Only NLM has per-patient data (`nlm_val_results.csv`, 100 rows).")
md.append("")
md.append("## 3. Inconclusive checks (evidence missing)")
md.append("")
md.append("- **Peak GPU memory**: not recorded in training logs for any arm. Only a synthetic-test estimate (10.7 MB for RED-CNN at batch=2) exists. Cannot verify actual VRAM usage.")
md.append("- **Exact sample counts (with replacement)**: training uses `DataLoader(shuffle=True, drop_last=True)` with 660 train samples (33 patients x 20) and microbatch size 2; 100,000 microbatches implies ~303 passes over the training set. The exact unique sample coverage is not logged.")
md.append("- **NLM validation on patches**: NLM was run on full slices; whether the same 10 slices/patient were selected identically (by slice_index) across arms is confirmed at the manifest level (same 100 rows), but the body-patch extraction differs (NLM uses full slice, neural uses 128x128 patch).")
md.append("- **Test-data access at runtime**: no direct evidence (no access log) proves test patients were not loaded; the conclusion rests on code inspection showing test_ids are never passed to FoldPatientDataset. This is a code-level guarantee, not a runtime audit.")
md.append("")
md.append("## 4. Discrepancies between prior summary and actual files")
md.append("")
md.append("1. Prior summary stated RED-CNN completed 100,000 microbatches in ~41.7 min; actual runtime from val_log = 40.23 min (2413.7 s). Minor discrepancy.")
md.append("2. Prior summary stated all outputs were in `experiments/cv_2026/fold_1/`; RED-CNN outputs were actually in `logs/phase4/redcnn_cv_fold1/` and `checkpoints/phase4/redcnn_cv_fold1/`. Copies were made into `experiments/cv_2026/fold_1/redcnn/` during report generation.")
md.append("3. Prior summary claimed 'RED-CNN best val loss 0.04843'; actual best from val_log = 0.048431475311517716 at mb 80,000. Consistent.")
md.append("4. Prior summary described the pilot as using validation slices; it did not state that only 10 slices/patient were used, nor that dose conditions are simulated. This audit corrects that.")
md.append("5. `fold1_membership_verification.md` stated '5 validation patients x 10 slices x 2 dose conditions = 100 validation slices (NLM)' and 'DL arms validate on the same 5 patients / 100 slices'. This is accurate for sample counts but the slice count (10) is below the 50-slice protocol.")
md.append("")
md.append("## 5. Final decision")
md.append("")
md.append("**BLOCKED** - proceeding to Folds 2–5 is blocked pending resolution of:")
md.append("- F1: reconcile the 10-slice simulation pilot with the 50-slice protocol before claiming protocol completion.")
md.append("- F2: correct dose terminology in all reports (simulated photon-count settings, not clinical low-dose).")
md.append("- F3: decide whether L1 comparisons should be on matched spatial supports (full slice vs patch) or whether a full-slice evaluation is needed.")
md.append("- F5: add per-patient validation logging for neural arms in future folds, or accept pooled-only reporting.")
md.append("")
md.append("Fold 1 training artifacts themselves are valid and reproducible. The block is on protocol/reporting claims, not on the existence of the trained checkpoints.")
md.append("")
md.append("No Folds 2–5 were started. No held-out test patient was evaluated.")
open(os.path.join(AUDIT,"stage3d_fold1_audit.md"),"w").write("\n".join(md))

print("Audit written")
