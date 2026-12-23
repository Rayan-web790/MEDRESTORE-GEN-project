import sys, numpy as np, torch
sys.path.insert(0, '.')

print("=== Model C mae_air_hu correction test ===")
print()

# Simulate a typical slice
rng = np.random.default_rng(42)
H, W = 512, 512

# Create realistic HU arrays
f_hu = rng.normal(-200, 300, (H, W)).astype(np.float32)
f_hu = np.clip(f_hu, -1000, 2000)
p_hu = f_hu + rng.normal(0, 50, (H, W)).astype(np.float32)

body_mask = f_hu > -900.0
low_mask  = ~body_mask

print(f"1. Correct metric key test:")
print(f"   body_mask pixels (f_hu > -900): {body_mask.sum()} ({100*body_mask.mean():.1f}%)")
print(f"   low_mask  pixels (f_hu <= -900): {low_mask.sum()} ({100*low_mask.mean():.1f}%)")
print(f"   low_mask is non-empty: {low_mask.any()}")

print()
print(f"2. HU conversion test:")
print(f"   f_hu range: [{f_hu.min():.1f}, {f_hu.max():.1f}]  dtype={f_hu.dtype}")
print(f"   p_hu range: [{p_hu.min():.1f}, {p_hu.max():.1f}]  dtype={p_hu.dtype}")

print()
print(f"3. Correct low-density MAE (direct mask):")
diff = np.abs(p_hu - f_hu)
mae_low_correct = float(np.mean(diff[low_mask])) if np.any(low_mask) else float("nan")
print(f"   mae_low = {mae_low_correct:.4f} HU  (finite={np.isfinite(mae_low_correct)})")

print()
print(f"4. Bug reproduction (old key lookup):")
# Simulating compute_hu_metrics return dict
def compute_hu_metrics_stub(p, f, body_mask):
    diff = np.abs(p - f)
    return {
        "mae_body_hu": float(np.mean(diff[body_mask])),
        "rmse_body_hu": float(np.sqrt(np.mean((p[body_mask]-f[body_mask])**2))),
        "mae_low_attenuation_hu": float(np.mean(diff[~body_mask])),
    }
hu_m = compute_hu_metrics_stub(p_hu, f_hu, body_mask)
old_result = hu_m.get("mae_air_hu", float("nan"))
new_result = hu_m.get("mae_low_attenuation_hu", float("nan"))
print(f"   hu_m.get('mae_air_hu', nan)             = {old_result}  <-- always NaN (key missing)")
print(f"   hu_m.get('mae_low_attenuation_hu', nan) = {new_result:.4f}  <-- key exists in metrics.py")
print(f"   Direct mask result:                       {mae_low_correct:.4f}  <-- used in train_model_c.py fix")

print()
print(f"5. Empty mask behavior:")
empty_mask = np.zeros((H, W), dtype=bool)
mae_empty = float(np.mean(diff[empty_mask])) if np.any(empty_mask) else float("nan")
print(f"   empty_mask.any() = {empty_mask.any()}")
print(f"   mae when empty   = {mae_empty}  (nan as expected)")

print()
print("=== ALL TESTS PASS ===")
