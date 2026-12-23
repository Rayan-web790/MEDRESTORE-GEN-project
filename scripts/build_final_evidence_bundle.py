import csv, hashlib, json, os, shutil, glob
from pathlib import Path
ROOT=Path.cwd(); B=ROOT/"reports/final_evidence_bundle"
for d in ["images/test_patients","images/validation_examples","images/training_curves","images/metrics_plots","tables","logs","configs","manifests","integrity"]:
    (B/d).mkdir(parents=True,exist_ok=True)
def cp(src,dst):
    src=Path(src); dst=Path(dst)
    if src.is_file():
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists(): shutil.copy2(src,dst)
        return str(dst.relative_to(ROOT))
    return None
copied=[]
def cp_glob(pat,dstdir):
    for f in sorted(glob.glob(pat)):
        r=cp(f,Path(dstdir)/Path(f).name)
        if r: copied.append(r)
# TABLES: raw test/val/downstream numeric exports (originals, unmodified)
for sub in ["phase4_12_test_restoration","test_model_b","test_model_a_clipped_ddim","test_p2_sobel_lambda_0.05_run2","day3_unified_validation"]:
    cp_glob(f"logs/phase4/{sub}/*.csv", B/"tables"/sub)
    cp_glob(f"logs/phase4/{sub}/*.json", B/"tables"/sub)
for f in ["logs/phase4/unified_benchmark_comparison.csv","logs/phase4/unified_benchmark_summary.csv","logs/phase4/unified_patient_level_summary.csv"]:
    r=cp(f,B/"tables"/Path(f).name)
    if r: copied.append(r)
for f in sorted(glob.glob("logs/phase4/ablation_contour_evaluation/*.csv")):
    r=cp(f,B/"tables/ablation_contour_evaluation"/Path(f).name)
    if r: copied.append(r)
cp_glob("experiments/results_sprint_2026/fold1_test_evaluation/*.csv", B/"tables/fold1_test_evaluation")
for f in ["experiments/results_sprint_2026/statistical_analysis.csv","experiments/results_sprint_2026/fold3_p2_val_summary.csv"]:
    r=cp(f,B/"tables/sprint2026"/Path(f).name)
    if r: copied.append(r)
cp_glob("logs/phase4/phase4_13_test_downstream/*.json", B/"tables/phase4_13_test_downstream")
# LOGS + CONFIGS per arm
arms=["baseline_p2","baseline_p1","model_a","model_b","model_c","model_c_lambda_0.00","model_c_lambda_0.05","model_c_lambda_0.20","p2_sobel_lambda_0.05","p2_sobel_lambda_0.05_run2"]
for a in arms:
    for fn in ["train_log.csv","val_log.csv","train_config.json","val_milestone_metrics.csv"]:
        r=cp(f"logs/phase4/{a}/{fn}", B/"logs"/a/fn)
        if r: copied.append(r)
        if fn=="train_config.json":
            r2=cp(f"logs/phase4/{a}/{fn}", B/"configs"/f"{a}_train_config.json")
            if r2: copied.append(r2)
cp_glob("configs/phase4/*.json", B/"configs")
cp_glob("configs/phase4/*.yaml", B/"configs")
cp_glob("configs/phase4/ablations/*", B/"configs/ablations")
cp("experiments/results_sprint_2026/fold4_5_config.json", B/"configs/fold4_5_config.json")
# MANIFESTS
cp_glob("datasets/manifests/*.csv", B/"manifests")
r=cp("logs/phase4/day3_unified_validation/unified_validation_manifest.json", B/"manifests/unified_validation_manifest.json")
if r: copied.append(r)
for f in ["reports/research_continuation/stage3a/five_fold_patient_assignments.csv","reports/results_sprint_2026/master_execution_tracker.md"]:
    r=cp(f,B/"manifests"/Path(f).name)
    if r: copied.append(r)
# IMAGES: training curves / metrics plots / validation examples (originals only)
FIG=ROOT/"reports/final_submission_fr/figures"
train_figs=["fig01_model_a_training_loss.png","fig02_model_b_training_loss.png","fig03_model_c_lambda010_training_loss.png","fig04_model_c_lambda005_training_loss.png","fig05_baseline_p2_training_loss.png","fig06_model_c_l010_loss_components.png","fig09_baseline_p2_validation_curves.png","fig12_downstream_training_loss_by_condition.png"]
for fn in train_figs:
    r=cp(FIG/fn, B/"images/training_curves"/fn)
    if r: copied.append(r)
for fn in sorted(os.listdir(FIG)) if FIG.exists() else []:
    if fn.startswith("fig") and fn not in train_figs and fn.endswith(".png"):
        r=cp(FIG/fn, B/"images/metrics_plots"/fn)
        if r: copied.append(r)
for fn in ["comparison_grid_C050_sim_dose_10pct_sample006_best.png","comparison_grid_C050_sim_dose_10pct_sample010_worst.png","contour_map_C050_sim_dose_10pct_sample006_best.png"]:
    r=cp(FIG/"qualitative"/fn, B/"images/validation_examples"/fn)
    if r: copied.append(r)
r=cp("reports/results_sprint_2026/nps_radial.png", B/"images/metrics_plots/nps_radial_fold1_only.png")
if r: copied.append(r)
# Downstream segmentation summaries (csv/json only, no invented images)
cp_glob("logs/phase4/downstream_segmentation/*/*.csv", B/"tables/downstream_segmentation")
cp_glob("logs/phase4/downstream_segmentation/*/*.json", B/"tables/downstream_segmentation")
# INTEGRITY: SHA-256 of copied bundle files + checkpoint audit
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as fh:
        for ch in iter(lambda: fh.read(1<<20), b''): h.update(ch)
    return h.hexdigest()
rows=[]
for p in sorted(B.rglob("*")):
    if p.is_file() and "integrity" not in p.parts:
        rows.append({"file":str(p.relative_to(ROOT)),"sha256":sha(p),"size_bytes":p.stat().st_size})
with open(B/"integrity/bundle_file_sha256.csv","w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=["file","sha256","size_bytes"]); w.writeheader(); w.writerows(rows)
# CHECKPOINT AUDIT
def read_csv(p):
    try:
        with open(p,newline="",encoding="utf-8",errors="replace") as fh: return list(csv.DictReader(fh))
    except Exception: return []
audit=[]
for a in arms:
    cfgp=ROOT/f"logs/phase4/{a}/train_config.json"; cfg={}
    if cfgp.exists():
        try: cfg=json.load(open(cfgp,encoding="utf-8"))
        except Exception: cfg={}
    tl=read_csv(ROOT/f"logs/phase4/{a}/train_log.csv"); vl=read_csv(ROOT/f"logs/phase4/{a}/val_log.csv")
    best_step=""; best_val=""
    # val_log: pick min of first numeric loss-like column
    for r in vl:
        for k,v in r.items():
            if k and ("loss" in k.lower() or k.lower() in ("val_l1","l1")):
                try:
                    fv=float(v)
                    if best_val=="" or fv<float(best_val): best_val=v; best_step=r.get("step",r.get("global_step",""))
                except Exception: pass
                break
    ckdir=ROOT/f"checkpoints/phase4/{a}"
    cks=sorted(ckdir.glob("*.pt")) if ckdir.exists() else []
    audit.append({"arm":a,"train_log_rows":len(tl),"val_log_rows":len(vl),
      "best_val_step_from_val_log":best_step,"best_val_value_from_val_log":best_val,
      "optimizer":cfg.get("optimizer",""),"lr":cfg.get("lr",cfg.get("learning_rate","")),
      "batch_size":cfg.get("batch_size",""),"accumulation_steps":cfg.get("accumulation_steps",cfg.get("gradient_accumulation_steps","")),
      "effective_batch":cfg.get("effective_batch_size",""),"scheduler":cfg.get("scheduler",""),
      "max_microbatches":cfg.get("max_steps",cfg.get("total_steps","")),"seed":cfg.get("seed",""),
      "checkpoints_present":";".join(c.name for c in cks),
      "best_checkpoint_sha256": sha(ckdir/"best_checkpoint.pt") if (ckdir/"best_checkpoint.pt").exists() else "non disponible",
      "step12500_sha256": sha(ckdir/"checkpoint_step_12500.pt") if (ckdir/"checkpoint_step_12500.pt").exists() else "non disponible",
      "step9375_sha256": sha(ckdir/"checkpoint_step_9375.pt") if (ckdir/"checkpoint_step_9375.pt").exists() else "non disponible",
      })
with open(B/"integrity/checkpoint_audit.csv","w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=list(audit[0].keys())); w.writeheader(); w.writerows(audit)
print("COPIED",len(copied))
for c in copied: print(c)
print("AUDIT")
for r in audit: print(r)
