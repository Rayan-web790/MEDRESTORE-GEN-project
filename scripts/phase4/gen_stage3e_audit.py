import csv, os

OUT = "reports/research_continuation/stage3e_protocol_reconciliation"
os.makedirs(OUT, exist_ok=True)

# Discrepancy matrix
dm = [
 ("D1","Slice count","Fold 1 validation used 10 slices/patient, not 50","Confirmed","phase4_multidose manifest: 10 slices x 2 dose = 20 rows/patient; paired_slice_manifest: 50 slices/patient","Protocol mismatch; cannot claim 50-slice completion","Rerun under a frozen 50-slice manifest or document 10-slice as engineering pilot only"),
 ("D2","Slice identity","The 10 multidose slices do not coincide with the 50 paired slices (0 of 10 z-positions match)","Confirmed","Overlap check: 0/10 z-positions in paired manifest for every patient","Slice sets are disjoint; results are not comparable to 50-slice evaluation","Define one frozen slice manifest used by all arms and folds"),
 ("D3","Dose provenance","sim_dose_10pct/25pct are simulated photon-count reconstructions, not clinical low-dose CT","Confirmed","dose_simulation.yaml: I0=10000/25000 Poisson noise on full-dose projections; real_low_dose_dataset_readiness.md describes separate TCIA low-dose series","Terminology error if called clinical low-dose","Use 'simulated photon-count settings'; state separately the real TCIA low-dose series"),
 ("D4","Evaluation support","Neural arms validate on 128x128 patches; NLM on full 512x512 slices","Confirmed","train_baseline_p2_cv.py val_loader_fast uses val_dataset_patch; eval_nlm_fold1.py uses full slices","L1 values not on identical spatial support","Define one shared evaluation procedure on identical images and coordinates"),
 ("D5","Checkpoint selection","P2+Sobel selected by combined L1+Sobel objective, not L1 alone","Confirmed","best_checkpoint stores val_loss=0.05608 (total); val_log has val_loss_total and val_loss_l1","Selection criterion differs from P2/RED-CNN","Predeclare a single validation metric for checkpoint selection"),
 ("D6","Per-patient metrics","Neural validation logs store only pooled mean L1; no per-patient breakdown","Confirmed","val_log.csv has microbatch,opt_step,val_loss,elapsed_sec only","Cannot do patient-level statistics for neural arms","Add per-patient validation logging"),
 ("D7","Training speed","RED-CNN ~3.6x faster per microbatch than P2 (41 vs ~11-40 mb/s)","Confirmed","training logs","Runtime differs; not a correctness issue","Document; not a protocol blocker"),
 ("D8","Output location","RED-CNN wrote to logs/phase4 and checkpoints/phase4, not experiments/cv_2026/fold_1","Confirmed","train_baseline_redcnn_cv.py defaults","Output isolation violated; remediated by copy","Use fold-specific output paths in future folds"),
 ("D9","Validation sample count","All arms use 100 samples/patient-set (10 slices x 2 dose x 5 patients)","Confirmed","manifest and val_logs","Consistent across arms; but only 10 slices","Reconcile to 50 slices"),
 ("D10","Statistical power","5 validation patients -> min Wilcoxon p = 0.0625, not significant at alpha 0.05","Confirmed","cv_protocol.md section 7","Per-fold significance impossible","Aggregate across 5 folds; report as pilot"),
]
with open(os.path.join(OUT,"stage3e_fold1_discrepancy_matrix.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["id","category","discrepancy","status","evidence","impact","resolution"])
    for r in dm: w.writerow(r)

# Readiness checklist
rc = [
 ("R1","Frozen 50-slice manifest defined and versioned","NOT MET","No manifest with 50 slices in phase4_multidose format","BLOCKING"),
 ("R2","Shared evaluation script implemented and reviewed","NOT MET","No common evaluation procedure exists","BLOCKING"),
 ("R3","Checkpoint selection policy predeclared and applied to all arms","PARTIAL","Policy proposed in stage3e_checkpoint_selection_policy.md; not yet applied","BLOCKING"),
 ("R4","Dose provenance statement approved","PARTIAL","Draft in stage3e_data_provenance_statement.md","BLOCKING"),
 ("R5","Per-patient validation logging added to neural scripts","NOT MET","val_log.csv stores pooled mean only","BLOCKING"),
 ("R6","Fold 1 pilot documented as engineering pilot only","MET","stage3d_fold1_audit.md and stage3e report state this","NON-BLOCKING"),
 ("R7","Protected files verified unchanged","MET","stage3d_fold1_integrity_verification.csv: 12/12 UNCHANGED","NON-BLOCKING"),
 ("R8","Patient isolation verified from code","MET","stage3d_fold1_patient_isolation_audit.csv","NON-BLOCKING"),
 ("R9","Professor input on 50-slice vs 10-slice and dose provenance","NOT MET","Open questions listed in stage3e report","BLOCKING"),
 ("R10","Folds 2-5 not started","MET","No fold_2..5 directories or runs","NON-BLOCKING"),
]
with open(os.path.join(OUT,"stage3e_execution_readiness_checklist.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["id","prerequisite","status","evidence","blocking"])
    for r in rc: w.writerow(r)

print("CSVs written")
