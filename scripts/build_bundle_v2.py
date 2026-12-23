import csv, hashlib, json, os, shutil, glob, sys
from pathlib import Path
from collections import Counter
ROOT=Path.cwd(); B=ROOT/"reports/final_evidence_bundle"
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as fh:
        for ch in iter(lambda: fh.read(1<<20), b''): h.update(ch)
    return h.hexdigest()

if "--hash-only" in sys.argv:
    rows=[]
    for p in sorted(B.rglob("*")):
        if p.is_file() and "integrity" not in p.parts and p.name!="MedRestore_Final_Evidence_Bundle.zip":
            rows.append({"file":str(p.relative_to(ROOT)),"sha256":sha(p),"size_bytes":p.stat().st_size})
    with open(B/"integrity/bundle_file_sha256.csv","w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=["file","sha256","size_bytes"]); w.writeheader(); w.writerows(rows)
    print("HASH_ONLY files=",len(rows)); sys.exit(0)

# ---------- downstream de-flatten (bundle only) ----------
src_ds=ROOT/"logs/phase4/downstream_segmentation"; dst_ds=B/"tables/downstream_segmentation"
print("DS_SRC_TRAINLOG", len(list(src_ds.rglob("train_log.csv"))) if src_ds.exists() else 0)
# remove flat files directly under dst_ds (previous flattened copy)
if dst_ds.exists():
    for p in list(dst_ds.iterdir()):
        if p.is_file(): p.unlink(); print("REMOVED_FLAT", p.name)
copied_ds=0
if src_ds.exists():
    for p in sorted(src_ds.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".csv",".json"):
            d=dst_ds/p.relative_to(src_ds); d.parent.mkdir(parents=True,exist_ok=True)
            if not d.exists(): shutil.copy2(p,d)
            copied_ds+=1
ds_bundle=len(list(dst_ds.rglob("train_log.csv"))) if dst_ds.exists() else 0
ds_src=len(list(src_ds.rglob("train_log.csv"))) if src_ds.exists() else 0
print(f"DOWNSTREAM_ECART={ds_src-ds_bundle} src_trainlog={ds_src} bundle_trainlog={ds_bundle} copied_files={copied_ds}")

# ---------- inventories ----------
for pat,label in [("logs/**/*.png","logs_png"),("datasets/processed/phase4_multidose/**/*.png","processed_png")]:
    print(label, len(glob.glob(pat,recursive=True)))
pt=sorted(glob.glob("datasets/processed/phase4_multidose/test/*.pt"))
print("TEST_PT", [os.path.basename(x) for x in pt])
png_found=len(glob.glob("logs/**/*.png",recursive=True))+len(glob.glob("datasets/processed/phase4_multidose/**/*.png",recursive=True))
# restored-planche PNGs: any png under logs (none expected) - conservatively count all
print(f"PLANCHES_PNG_TEST_TROUVES={png_found}")
for sub in ["test_model_a_clipped_ddim","test_model_b","test_p2_sobel_lambda_0.05_run2","phase4_12_test_restoration","day3_unified_validation","phase4_13_test_downstream","downstream_segmentation","test_model_a"]:
    d=ROOT/"logs/phase4"/sub
    if d.exists():
        print("ARM_DIR",sub,"csv",len(list(d.rglob("*.csv"))),"json",len(list(d.rglob("*.json"))),"png",len(list(d.rglob("*.png"))))
    else: print("ARM_DIR_ABSENT",sub)

# ---------- protocol + patient split + manifests ----------
for pf in ["configs/phase4/frozen_evaluation_protocol.json"]:
    if os.path.exists(pf):
        pj=json.load(open(pf,encoding="utf-8"))
        print("PROTOCOL_TOP_LEVEL_KEYS", list(pj.keys()))
        for k in pj.keys():
            if any(s in k.lower() for s in ["hu","body","mask","valid","test","frozen","patient"]):
                print("PROTOCOL_FIELD",k, str(pj[k])[:500])
    else: print("PROTOCOL_ABSENT",pf)
rows=list(csv.DictReader(open(ROOT/"datasets/manifests/patient_split.csv",encoding="utf-8")))
print("PATIENT_SPLIT_COUNTS", dict(Counter(r.get("split","") for r in rows)), "n=",len(rows))
print("PATIENT_SPLIT_SHA", sha(ROOT/"datasets/manifests/patient_split.csv"))
for f in sorted(glob.glob("datasets/manifests/*.csv")):
    rr=list(csv.DictReader(open(f,encoding="utf-8",errors="replace")))
    print("MANIFEST",os.path.basename(f),"rows",len(rr),"cols",list(rr[0].keys())[:8] if rr else [])

# ---------- unified manifest metrics + checkpoints ----------
man=json.load(open(ROOT/"logs/phase4/day3_unified_validation/unified_validation_manifest.json",encoding="utf-8"))
print("UNIFIED_KEYS", list(man.keys()))
for k in man:
    if "checkpoint" in k.lower() or "arm" in k.lower() or "patient" in k.lower() or "sample" in k.lower() or "dose" in k.lower():
        print("UNIFIED_FIELD",k,str(man[k])[:1200])
defs=man.get("metric_definitions",{})
print("METRIC_DEFS", list(defs.keys()))
ml=json.load(open(ROOT/"logs/phase4/phase4_12_test_restoration/metrics_list.json",encoding="utf-8")) if os.path.exists(ROOT/"logs/phase4/phase4_12_test_restoration/metrics_list.json") else []
print("METRICS_LIST_PHASE412", ml)
pb=json.load(open(ROOT/"logs/phase4/phase4_12_test_restoration/patient_balanced_summary.json",encoding="utf-8"))
print("PHASE412_ARM_KEYS", list(pb.keys()))
tim=json.load(open(ROOT/"logs/phase4/phase4_12_test_restoration/timing_results.json",encoding="utf-8"))
for k,v in tim.items(): print("TIMING",k, {kk:v[kk] for kk in v if kk!="raw_sec"} if isinstance(v,dict) else v)
# fold1 cohort
fc=ROOT/"experiments/results_sprint_2026/fold1_test_evaluation/fold1_test_cohort_summary.csv"
if fc.exists():
    print("FOLD1_COHORT", open(fc,encoding="utf-8").read()[:2000])
else: print("FOLD1_COHORT_ABSENT")

# data dictionary from defs (+metrics_list extras)
def unit_for(m):
    if m.endswith("_db") or "psnr" in m: return "dB"
    if m.endswith("_hu"): return "HU (UH)"
    if m.startswith("fcr"): return "fraction [0,1]"
    return "adimensionnel / non precise dans la source"
def sense_for(m):
    if m.startswith(("psnr","ssim")) or "dice" in m: return "↑"
    return "↓ (regle generique: erreur/fraction d'erreur)"
def mask_for(m,d):
    for frag in ["> -900","<= -900","body","outside","non-body","whole-image","512x512","centre","windows"]:
        pass
    if "ref_HU > -900" in d: return "ref_HU > -900 (corps)"
    if "ref_HU <= -900" in d: return "ref_HU <= -900 (hors-corps)"
    if "non-body" in d: return "non-body rempli a -1.0 (legacy)"
    if "whole-image" in d or "512x512" in d: return "whole-image 512x512 / tous pixels"
    if "body windows" in d: return "fenetres corps (centre dans body_mask)"
    return "non precise dans la definition lue"
# n_samples per patient from pb
ns=[]
try:
    for arm in pb.values():
        for pat in arm.get("per_patient",{}).values():
            if "n_samples" in pat: ns.append(pat["n_samples"])
except Exception as e: print("NSAMPLES_ERR",e)
Nagg=f"manifest samples_per_arm={man.get('samples_per_arm','non precise')} ; n_samples/patient phase412={Counter(ns) if ns else 'non precise'}"
dict_rows=[]
allm=list(dict.fromkeys(list(defs.keys())+ [m for m in ml if isinstance(m,str)]))
for m in allm:
    d=defs.get(m,"non presente dans metric_definitions du manifest lu")
    dict_rows.append({"metric":m,"definition":d,"unit":unit_for(m),"mask":mask_for(m,d),"sense":sense_for(m),"aggregation":"par coupe puis moyenne par patient (patient_balanced) et resume par bras/dose selon CSV copies","N":Nagg,"source":"logs/phase4/day3_unified_validation/unified_validation_manifest.json metric_definitions + metrics_list.json phase4_12"})
with open(B/"tables/data_dictionary.csv","w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=list(dict_rows[0].keys())); w.writeheader(); w.writerows(dict_rows)
print("DICTIONARY_ROWS",len(dict_rows))

# checkpoint strings search in test summaries
def find_ck(o,path=""):
    out=[]
    if isinstance(o,dict):
        for k,v in o.items():
            if "checkpoint" in k.lower() or "step" in k.lower(): out.append((path+"/"+k,str(v)[:300]))
            out+=find_ck(v,path+"/"+k)
    elif isinstance(o,list):
        for i,v in enumerate(o[:5]): out+=find_ck(v,f"{path}[{i}]")
    return out
ck_named={}
for sub in ["phase4_12_test_restoration","test_model_b","test_model_a_clipped_ddim","test_p2_sobel_lambda_0.05_run2"]:
    for jf in glob.glob(f"logs/phase4/{sub}/*.json"):
        try: hits=find_ck(json.load(open(jf,encoding="utf-8")))
        except Exception: hits=[]
        if hits: print("CK_NAMED",sub,os.path.basename(jf),hits[:6]); ck_named[sub]=hits

# ---------- checkpoint audit ----------
arms=["baseline_p2","model_a","model_b","model_c","model_c_lambda_0.00","model_c_lambda_0.05","model_c_lambda_0.20","p2_sobel_lambda_0.05","p2_sobel_lambda_0.05_run2","baseline_p1"]
ABS="non journalisé/absent du train_config lu"
audit=[]
try:
    import torch
except Exception: torch=None
def nparams(ck):
    if torch is None or not os.path.exists(ck): return ABS
    try:
        sd=torch.load(ck,map_location="cpu",weights_only=True)
        if isinstance(sd,dict) and "state_dict" in sd: sd=sd["state_dict"]
        tot=0
        def walk(x):
            nonlocal tot
            if hasattr(x,"numel"): tot+=x.numel()
            elif isinstance(x,dict):
                for v in x.values(): walk(v)
        walk(sd); return tot
    except Exception as e: return ABS+f" (chargement: {e})"
for a in arms:
    cfg={}
    cp_=ROOT/f"logs/phase4/{a}/train_config.json"
    if cp_.exists():
        try: cfg=json.load(open(cp_,encoding="utf-8"))
        except Exception: cfg={}
    print("CFG_KEYS",a,list(cfg.keys()))
    print("CFG_VALS",a,{k:cfg.get(k,ABS) for k in ["microbatch_size","accum_steps","effective_batch_size","total_microbatches","total_optimizer_steps","lr","min_lr","seed","lambda_contour","optimizer","scheduler","epochs"]})
    tl=list(csv.DictReader(open(ROOT/f"logs/phase4/{a}/train_log.csv",encoding="utf-8",errors="replace"))) if (ROOT/f"logs/phase4/{a}/train_log.csv").exists() else []
    vl=list(csv.DictReader(open(ROOT/f"logs/phase4/{a}/val_log.csv",encoding="utf-8",errors="replace"))) if (ROOT/f"logs/phase4/{a}/val_log.csv").exists() else []
    ms=list(csv.DictReader(open(ROOT/f"logs/phase4/{a}/val_milestone_metrics.csv",encoding="utf-8",errors="replace"))) if (ROOT/f"logs/phase4/{a}/val_milestone_metrics.csv").exists() else []
    src_rows=ms if ms else vl
    best={"step":"","microbatch":"","value":"","col":""}
    if src_rows:
        cols=list(src_rows[0].keys()); print("MILESTONE_COLS",a,cols,"rows",len(src_rows))
        for r in src_rows: print("MILESTONE_ROW",a,r)
        losscol=None
        for cand in cols:
            if cand and cand.lower() in ("val_loss","val_total_loss"): losscol=cand; break
        if losscol is None:
            for cand in cols:
                if cand and "loss" in cand.lower(): losscol=cand; break
        print("MILESTONE_LOSSCOL",a,losscol)
        if losscol:
            cand_rows=[]
            for r in src_rows:
                try: cand_rows.append((float(r[losscol]),r))
                except Exception: pass
            if cand_rows:
                mv,mr=min(cand_rows,key=lambda x:x[0])
                best={"value":mr[losscol],"col":losscol,"step":mr.get("opt_step",mr.get("milestone_opt_step","")),"microbatch":mr.get("microbatch",mr.get("milestone_microbatch",""))}
        print("MILESTONE_MIN",a,best)
    ckdir=ROOT/f"checkpoints/phase4/{a}"
    def csha(n): return sha(ckdir/n) if (ckdir/n).exists() else "non disponible"
    h_best,h9375,h12500,h_latest=csha("best_checkpoint.pt"),csha("checkpoint_step_9375.pt"),csha("checkpoint_step_12500.pt"),csha("latest_checkpoint.pt")
    eq9375=(h_best==h9375 and h_best!="non disponible"); eq12500=(h_best==h12500 and h_best!="non disponible"); eqlatest=(h_best==h_latest and h_best!="non disponible")
    print(f"CHECKPOINTS_BEST_EQ {a} best==9375:{eq9375} best==12500:{eq12500} best==latest:{eqlatest}")
    audit.append({"arm":a,"model_name":cfg.get("model_name",ABS),
      "train_log_rows":len(tl),"val_log_rows":len(vl),
      "best_source":("val_milestone_metrics.csv" if ms else "val_log.csv") if src_rows else ABS,
      "best_loss_column":best["col"] or ABS,"best_opt_step":best["step"] or ABS,"best_microbatch":best["microbatch"] or ABS,"best_val_value":best["value"] or ABS,
      "microbatch_size":cfg.get("microbatch_size",ABS),"accum_steps":cfg.get("accum_steps",ABS),"effective_batch_size":cfg.get("effective_batch_size",ABS),
      "total_microbatches":cfg.get("total_microbatches",ABS),"total_optimizer_steps":cfg.get("total_optimizer_steps",ABS),
      "lr":cfg.get("lr",ABS),"min_lr":cfg.get("min_lr",ABS),"seed":cfg.get("seed",ABS),"lambda_contour":cfg.get("lambda_contour",ABS),
      "optimizer":cfg.get("optimizer",ABS),"scheduler":cfg.get("scheduler",ABS),"epochs":cfg.get("epochs",ABS),
      "n_parameters":nparams(str(ckdir/"best_checkpoint.pt")),
      "train_time_gpu":ABS,
      "checkpoints_present":";".join(sorted(p.name for p in ckdir.glob("*.pt"))) if ckdir.exists() else "non disponible",
      "best_sha256":h_best,"step9375_sha256":h9375,"step12500_sha256":h12500,"latest_sha256":h_latest,
      "best_eq_9375":eq9375,"best_eq_12500":eq12500,"best_eq_latest":eqlatest,
      "checkpoint_test":"non nommé dans les sources lues — voir égalités de hash"})
with open(B/"integrity/checkpoint_audit.csv","w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=list(audit[0].keys())); w.writeheader(); w.writerows(audit)
print("AUDIT_ROWS",len(audit))

# ---------- planches inventory ----------
methods_metrics={
 "reference_pleine_dose":("sans objet — pas de bras de restauration"),
 "entree_degradee":("sans objet — pas de bras de restauration"),
 "NLM":("phase4_12" if "NLM" in str(pb.keys()) or (ROOT/"logs/phase4/phase4_12_test_restoration/restoration_summary.json").exists() else ABS),
 "Modele_A_original":("phase4_12" if "A" in pb else ABS),
 "Modele_A_ecrete_x0":("test_model_a_clipped_ddim" if (ROOT/"logs/phase4/test_model_a_clipped_ddim").exists() else ABS),
 "Modele_B_residuel":("test_model_b" if (ROOT/"logs/phase4/test_model_b").exists() else ABS),
 "Modele_C_lambda_0.05":("phase4_12" if (ROOT/"logs/phase4/phase4_12_test_restoration").exists() else ABS),
 "Modele_C_lambda_0.10":("phase4_12 (model_c lambda_contour a verifier modes) " if (ROOT/"logs/phase4/phase4_12_test_restoration").exists() else ABS),
 "P2_direct":("phase4_12" if "P2" in str(pb.keys()) else ABS),
 "P2_plus_Sobel":("test_p2_sobel_lambda_0.05_run2" if (ROOT/"logs/phase4/test_p2_sobel_lambda_0.05_run2").exists() else ABS)}
plan=[]
for pat in ["<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>","<LOCAL_PATIENT_ID>"]:
    for dose in ["dose10","dose25"]:
        for meth,(mstatus) in methods_metrics.items():
            plan.append({"patient":pat,"dose_condition":dose,"method":meth,
              "expected_file":f"test_{pat}_slice_XXX_{dose}_comparison.png",
              "slice_id":"non disponible — aucune planche exportee","position_Z":"non disponible — aucune planche exportee",
              "HU_window":"non disponible — aucune planche exportee",
              "planche_png_status":"non disponible",
              "metrics_csv_status":mstatus,
              "checkpoint_test":"non nommé dans les sources lues — voir égalités de hash",
              "reason":"aucun PNG restaure par coupe trouve sous logs/ ni datasets/processed/phase4_multidose/ au find du run"})
with open(B/"tables/test_planches_inventory.csv","w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=list(plan[0].keys())); w.writeheader(); w.writerows(plan)
print("PLANCHES_ROWS",len(plan))
for d,label in [("tables","tables"),("logs","logs"),("configs","configs"),("manifests","manifests"),("images","images")]:
    print("BUNDLE_COUNT",label,len(list((B/d).rglob("*.*"))) if (B/d).exists() else 0)
print(f"FINAL_VERDICTS PLANCHES_PNG_TEST_TROUVES={png_found} DOWNSTREAM_ECART={ds_src-ds_bundle}")
