import os, sys, hashlib, torch
sys.path.insert(0, '.')
from scripts.phase4.models.variants import ModelC_ContourResidualDDPM

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

ckpt_dir = "checkpoints/phase4/model_c"
ckpts = [
    "best_checkpoint.pt",
    "checkpoint_step_12500.pt",
    "checkpoint_step_9375.pt",
    "checkpoint_step_6250.pt",
    "checkpoint_step_3125.pt",
    "latest_checkpoint.pt",
]

print("=== MODEL C CHECKPOINT AUDIT ===")
loaded_dicts = {}

for name in ckpts:
    path = os.path.join(ckpt_dir, name)
    if not os.path.isfile(path):
        print(f"[MISSING] {name}")
        continue
    sz = os.path.getsize(path) / (1024**2)
    h = sha256(path)
    ck = torch.load(path, map_location="cpu")
    loaded_dicts[name] = ck
    
    mb = ck.get("microbatch", "N/A")
    step = ck.get("opt_step", "N/A")
    v_tot = ck.get("val_total_loss", "N/A")
    v_mse = ck.get("val_mse_loss", "N/A")
    v_cnt = ck.get("val_contour_loss", "N/A")
    b_val = ck.get("best_val_loss", "N/A")
    m_name = ck.get("model_name", "N/A")
    cfg_lambda = ck.get("config", {}).get("lambda_contour", "N/A")
    
    sd = ck.get("model_state_dict", {})
    nan_count = sum(torch.isnan(t).sum().item() for t in sd.values())
    inf_count = sum(torch.isinf(t).sum().item() for t in sd.values())
    has_opt = "optimizer_state_dict" in ck
    has_sched = "scheduler_state_dict" in ck
    
    # Load into architecture test
    model = ModelC_ContourResidualDDPM(lambda_contour=0.10)
    load_err = None
    try:
        model.load_state_dict(sd)
        load_ok = True
    except Exception as e:
        load_ok = False
        load_err = str(e)
    
    print(f"\n{name} ({sz:.2f} MB):")
    print(f"  SHA-256: {h}")
    print(f"  MB: {mb} | OptStep: {step} | Model: {m_name} | lambda: {cfg_lambda}")
    print(f"  val_total_loss: {v_tot} | val_mse: {v_mse} | val_contour: {v_cnt} | best_val: {b_val}")
    print(f"  NaNs: {nan_count} | Infs: {inf_count} | HasOpt: {has_opt} | HasSched: {has_sched} | LoadOK: {load_ok}")
    if not load_ok:
        print(f"  Load Error: {load_err}")

# Distinctness test between best and final (step 12500)
best_sd = loaded_dicts["best_checkpoint.pt"]["model_state_dict"]
final_sd = loaded_dicts["checkpoint_step_12500.pt"]["model_state_dict"]
latest_sd = loaded_dicts["latest_checkpoint.pt"]["model_state_dict"]

best_eq_final = all(torch.equal(best_sd[k], final_sd[k]) for k in best_sd)
latest_eq_final = all(torch.equal(latest_sd[k], final_sd[k]) for k in latest_sd)

print("\n--- SNAPSHOT DISTINCTNESS ---")
print(f"best_checkpoint.pt == checkpoint_step_12500.pt: {best_eq_final} (Expect False)")
print(f"latest_checkpoint.pt == checkpoint_step_12500.pt: {latest_eq_final} (Expect True)")
print(f"best_checkpoint microbatch: {loaded_dicts['best_checkpoint.pt'].get('microbatch')} (Expect 90000)")
print(f"checkpoint_step_12500 microbatch: {loaded_dicts['checkpoint_step_12500.pt'].get('microbatch')} (Expect 100000)")
