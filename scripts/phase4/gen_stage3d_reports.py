import csv, json, hashlib, os

OUT = "reports/research_continuation/stage3d_fold1"
os.makedirs(OUT, exist_ok=True)

fd = json.load(open("reports/research_continuation/stage3a/fold_details.json"))
f1 = fd["1"]
train_ids = f1["train"]; val_ids = f1["val"]; test_ids = f1["test"]

rows = list(csv.DictReader(open("reports/research_continuation/stage3a/five_fold_patient_assignments.csv")))
psc = {r["patient_id"]: r["scanner_model"] for r in rows}
from collections import Counter
train_sc = Counter(psc[p] for p in train_ids)
val_sc = Counter(psc[p] for p in val_ids)
test_sc = Counter(psc[p] for p in test_ids)

audit = {r["patient_id"]: r for r in csv.DictReader(open("reports/research_continuation/stage3a/cv_data_integrity_audit.csv"))}

# 1. fold1_membership_verification.md
md = []
md.append("# Fold 1 Membership Verification")
md.append("")
md.append("Stage 3D - Fold 1 real-patient training pilot")
md.append("")
md.append("## 1. Fold assignment source")
md.append("- Authoritative source: `reports/research_continuation/stage3a/fold_details.json`")
md.append("- Fold manifest SHA-256: `a5c490b638eba67c3bd44f4d61b58439c48658057b7088652d45f7c7f975c7cd`")
md.append("- Five-fold assignments: `reports/research_continuation/stage3a/five_fold_patient_assignments.csv`")
md.append("")
md.append("## 2. Patient counts (Fold 1)")
md.append("")
md.append("| Role | n_patients | Flash | AS+ |")
md.append("|---|---|---|---|")
md.append("| Train | %d | %d | %d |" % (len(train_ids), train_sc.get('Somatom Definition Flash',0), train_sc.get('SOMATOM Definition AS+',0)))
md.append("| Validation | %d | %d | %d |" % (len(val_ids), val_sc.get('Somatom Definition Flash',0), val_sc.get('SOMATOM Definition AS+',0)))
md.append("| Held-out test | %d | %d | %d |" % (len(test_ids), test_sc.get('Somatom Definition Flash',0), test_sc.get('SOMATOM Definition AS+',0)))
md.append("| Total | %d | %d | %d |" % (len(train_ids)+len(val_ids)+len(test_ids), train_sc.get('Somatom Definition Flash',0)+val_sc.get('Somatom Definition Flash',0)+test_sc.get('Somatom Definition Flash',0), train_sc.get('SOMATOM Definition AS+',0)+val_sc.get('SOMATOM Definition AS+',0)+test_sc.get('SOMATOM Definition AS+',0)))
md.append("")
md.append("## 3. Disjointness verification")
md.append("")
tr, va, te = set(train_ids), set(val_ids), set(test_ids)
md.append("- Train intersect Validation: %d (must be 0)" % len(tr & va))
md.append("- Train intersect Test: %d (must be 0)" % len(tr & te))
md.append("- Validation intersect Test: %d (must be 0)" % len(va & te))
md.append("- Union size: %d (must be 49)" % len(tr | va | te))
md.append("- All 49 patients appear exactly once: %s" % ('PASS' if len(tr|va|te)==49 and not (tr&va) and not (tr&te) and not (va&te) else 'FAIL'))
md.append("")
md.append("## 4. Train patient IDs (33)")
md.append(", ".join(sorted(train_ids)))
md.append("")
md.append("## 5. Validation patient IDs (5)")
md.append(", ".join(sorted(val_ids)))
md.append("")
md.append("## 6. Held-out test patient IDs (11, never accessed)")
md.append(", ".join(sorted(test_ids)))
md.append("")
md.append("## 7. Paired slice counts (validation patients)")
md.append("")
md.append("| Patient | Scanner | n_paired_slices |")
md.append("|---|---|---|")
for p in sorted(val_ids):
    md.append("| %s | %s | %s |" % (p, psc[p], audit[p]['n_paired_slices']))
md.append("")
md.append("## 8. Validation slice budget")
md.append("- 5 validation patients x 10 slices x 2 dose conditions (10%, 25%) = 100 validation slices (NLM).")
md.append("- DL arms validate on the same 5 patients / 100 slices via the fold-specific dataset.")
md.append("")
md.append("## 9. Test-data access statement")
md.append("- No training, validation, or evaluation process opened, loaded, inspected, or calculated metrics on any of the 11 held-out test patients.")
md.append("- Test patient IDs appear in run_config/train_config as metadata only.")
md.append("")
open(os.path.join(OUT,"fold1_membership_verification.md"),"w").write("\n".join(md))

# 2. fold1_training_execution_log.csv
p2_val = list(csv.DictReader(open("experiments/cv_2026/fold_1/p2/val_log.csv")))
p2_best = min(p2_val, key=lambda r: float(r["val_loss"]))
p2s_val = list(csv.DictReader(open("experiments/cv_2026/fold_1/p2_sobel/val_log.csv")))
p2s_best = min(p2s_val, key=lambda r: float(r["val_loss_total"]))
rc_val = list(csv.DictReader(open("experiments/cv_2026/fold_1/redcnn/val_log.csv")))
rc_best = min(rc_val, key=lambda r: float(r["val_loss"]))
nlm_summary = json.load(open("experiments/cv_2026/fold_1/nlm/nlm_summary.json"))

exec_rows = []
exec_rows.append({"arm":"NLM","fold_id":1,"n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "total_microbatches":"N/A (fixed filter)","total_optimizer_steps":"N/A",
  "best_val_loss":nlm_summary["mean_l1_loss"],"best_val_microbatch":"N/A","best_val_opt_step":"N/A",
  "final_val_loss":nlm_summary["mean_l1_loss"],"runtime_sec":nlm_summary["runtime_sec"],
  "runtime_min":nlm_summary["runtime_min"],"device":"CPU","seed":42,
  "checkpoint_path":"N/A (fixed filter, no checkpoint)","log_dir":"experiments/cv_2026/fold_1/nlm"})
exec_rows.append({"arm":"P2","fold_id":1,"n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "total_microbatches":100000,"total_optimizer_steps":12500,
  "best_val_loss":float(p2_best["val_loss"]),"best_val_microbatch":int(p2_best["microbatch"]),"best_val_opt_step":int(p2_best["opt_step"]),
  "final_val_loss":float(p2_val[-1]["val_loss"]),"runtime_sec":float(p2_val[-1]["elapsed_sec"]),
  "runtime_min":round(float(p2_val[-1]["elapsed_sec"])/60,4),"device":"GPU (CUDA)","seed":42,
  "checkpoint_path":"experiments/cv_2026/fold_1/p2/best_checkpoint.pt","log_dir":"experiments/cv_2026/fold_1/p2"})
exec_rows.append({"arm":"P2+Sobel","fold_id":1,"n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "total_microbatches":100000,"total_optimizer_steps":12500,
  "best_val_loss":float(p2s_best["val_loss_total"]),"best_val_microbatch":int(p2s_best["microbatch"]),"best_val_opt_step":int(p2s_best["opt_step"]),
  "final_val_loss":float(p2s_val[-1]["val_loss_total"]),"runtime_sec":float(p2s_val[-1]["elapsed_sec"]),
  "runtime_min":round(float(p2s_val[-1]["elapsed_sec"])/60,4),"device":"GPU (CUDA)","seed":42,
  "checkpoint_path":"experiments/cv_2026/fold_1/p2_sobel/best_checkpoint.pt","log_dir":"experiments/cv_2026/fold_1/p2_sobel"})
exec_rows.append({"arm":"RED-CNN","fold_id":1,"n_train_patients":len(train_ids),"n_val_patients":len(val_ids),"n_test_patients":len(test_ids),
  "total_microbatches":100000,"total_optimizer_steps":12500,
  "best_val_loss":float(rc_best["val_loss"]),"best_val_microbatch":int(rc_best["microbatch"]),"best_val_opt_step":int(rc_best["opt_step"]),
  "final_val_loss":float(rc_val[-1]["val_loss"]),"runtime_sec":float(rc_val[-1]["elapsed_sec"]),
  "runtime_min":round(float(rc_val[-1]["elapsed_sec"])/60,4),"device":"GPU (CUDA)","seed":42,
  "checkpoint_path":"experiments/cv_2026/fold_1/redcnn/checkpoints/best_checkpoint.pt","log_dir":"experiments/cv_2026/fold_1/redcnn"})
fields = ["arm","fold_id","n_train_patients","n_val_patients","n_test_patients","total_microbatches","total_optimizer_steps",
          "best_val_loss","best_val_microbatch","best_val_opt_step","final_val_loss","runtime_sec","runtime_min","device","seed","checkpoint_path","log_dir"]
with open(os.path.join(OUT,"fold1_training_execution_log.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for r in exec_rows: w.writerow(r)

# 3. fold1_validation_metrics.csv
vm_rows = []
vm_rows.append({"arm":"NLM","microbatch":"N/A","opt_step":"N/A","metric":"mean_l1_loss","value":nlm_summary["mean_l1_loss"],"elapsed_sec":nlm_summary["runtime_sec"]})
vm_rows.append({"arm":"NLM","microbatch":"N/A","opt_step":"N/A","metric":"mean_mae_body_hu","value":nlm_summary["mean_mae_body_hu"],"elapsed_sec":nlm_summary["runtime_sec"]})
for r in p2_val:
    vm_rows.append({"arm":"P2","microbatch":r["microbatch"],"opt_step":r["opt_step"],"metric":"val_loss","value":r["val_loss"],"elapsed_sec":r["elapsed_sec"]})
for r in p2s_val:
    vm_rows.append({"arm":"P2+Sobel","microbatch":r["microbatch"],"opt_step":r["opt_step"],"metric":"val_loss_total","value":r["val_loss_total"],"elapsed_sec":r["elapsed_sec"]})
    vm_rows.append({"arm":"P2+Sobel","microbatch":r["microbatch"],"opt_step":r["opt_step"],"metric":"val_loss_l1","value":r["val_loss_l1"],"elapsed_sec":r["elapsed_sec"]})
    vm_rows.append({"arm":"P2+Sobel","microbatch":r["microbatch"],"opt_step":r["opt_step"],"metric":"val_loss_sobel","value":r["val_loss_sobel"],"elapsed_sec":r["elapsed_sec"]})
for r in rc_val:
    vm_rows.append({"arm":"RED-CNN","microbatch":r["microbatch"],"opt_step":r["opt_step"],"metric":"val_loss","value":r["val_loss"],"elapsed_sec":r["elapsed_sec"]})
with open(os.path.join(OUT,"fold1_validation_metrics.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["arm","microbatch","opt_step","metric","value","elapsed_sec"]); w.writeheader()
    for r in vm_rows: w.writerow(r)

# 4. fold1_checkpoint_manifest.csv
ckpt_rows = []
for arm,d in [("P2","experiments/cv_2026/fold_1/p2"),("P2+Sobel","experiments/cv_2026/fold_1/p2_sobel")]:
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".pt"):
            p=d+"/"+fn
            ckpt_rows.append({"arm":arm,"filename":fn,"path":p,"size_bytes":os.path.getsize(p),
                             "sha256":hashlib.sha256(open(p,"rb").read()).hexdigest()})
for fn in sorted(os.listdir("experiments/cv_2026/fold_1/redcnn/checkpoints")):
    if fn.endswith(".pt"):
        p="experiments/cv_2026/fold_1/redcnn/checkpoints/"+fn
        ckpt_rows.append({"arm":"RED-CNN","filename":fn,"path":p,"size_bytes":os.path.getsize(p),
                         "sha256":hashlib.sha256(open(p,"rb").read()).hexdigest()})
with open(os.path.join(OUT,"fold1_checkpoint_manifest.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["arm","filename","path","size_bytes","sha256"]); w.writeheader()
    for r in ckpt_rows: w.writerow(r)

# 6. fold1_integrity_verification.csv
prot = list(csv.DictReader(open("reports/research_continuation/stage3c/stage3c_protection_manifest.csv")))
integ_rows = []
for r in prot:
    p = r["file_path"]
    if os.path.exists(p):
        h = hashlib.sha256(open(p,"rb").read()).hexdigest()
        sz = os.path.getsize(p)
        status = "UNCHANGED" if (h==r["sha256"] and sz==int(r["size_bytes"])) else "MODIFIED"
    else:
        h="MISSING"; sz=0; status="MISSING"
    integ_rows.append({"file_path":p,"protected_category":r["protected_category"],
                      "recorded_sha256":r["sha256"],"current_sha256":h,
                      "recorded_size_bytes":r["size_bytes"],"current_size_bytes":sz,
                      "status":status})
with open(os.path.join(OUT,"fold1_integrity_verification.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["file_path","protected_category","recorded_sha256","current_sha256","recorded_size_bytes","current_size_bytes","status"]); w.writeheader()
    for r in integ_rows: w.writerow(r)

print("CSV + membership report written")
