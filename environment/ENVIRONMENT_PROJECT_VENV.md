# Phase 4.18 — Project Virtual Environment Snapshot

**Project:** MedRestore Gen
**Phase:** 4.18 (environment correction)
**Date:** 24 November 2026
**Status:** Corrected environment snapshot generated from the project `.venv`.

## 1. Interpreter identity

| Property | Value |
|---|---|
| Interpreter | `./.venv/Scripts/python.exe` |
| Python version | 3.12.10 |
| torch | 2.12.1+cu126 |
| CUDA | 12.6 |
| scikit-image | 0.26.0 (required — see §3) |
| monai | not installed (correctly unnecessary) |
| denoising-diffusion-pytorch | not installed (conceptual reference only) |

## 2. Superseded snapshot

The Phase 4.16 environment snapshot (`environment/ENVIRONMENT.md` and `environment/requirements-lock-windows.txt`) was generated from a **global** Python 3.12 interpreter, not the project `.venv`. It lists 244 distributions and omits `scikit-image`. It is **superseded** by this snapshot and must not be used for reproduction.

- Superseded file: `environment/ENVIRONMENT.md`
- Superseded lock: `environment/requirements-lock-windows.txt`
- Corrected lock: `environment/requirements-lock-project-venv.txt` (249 distributions, generated via `pip freeze` from `./.venv/Scripts/python.exe`)

## 3. Why scikit-image is required

`scikit-image==0.26.0` is imported by active pipeline code in two independent roles:

1. **Metrics:** `scripts/phase4/evaluation/metrics.py` and `metrics_corrected.py` compute PSNR and SSIM via `skimage.metrics`. Without scikit-image there are no evaluation metrics.
2. **NLM baseline and dose simulator:** `scripts/phase4/models/variants.py` imports `skimage.restoration.denoise_nl_means` and `estimate_sigma` (baseline P1). `scripts/phase4/simulate_projection_dose.py`, `generate_multidose_dataset.py`, and `verify_multidose_integrity.py` import `from skimage.transform import radon, iradon`.

Removing scikit-image would delete the metrics, the P1 baseline, and the ability to regenerate the simulated low-dose dataset.

## 4. Why MONAI is not required

Zero imports of `monai` exist anywhere in `scripts/`. MONAI is neither installed nor referenced by code. Its absence is correct and has no reproducibility consequence.

## 5. Why denoising-diffusion-pytorch is not required

The package is not installed, not vendored, and not imported. `scripts/phase4/models/diffusion.py` is an original implementation of standard DDPM/DDIM mathematics. No code was copied; the library appears only as a conceptual reference in prose.

## 6. Reproduction instructions

```bash
# Create and activate the project venv
python -m venv .venv
.venv/Scripts/activate  # Windows
# or: source .venv/bin/activate  # Linux/macOS

# Install dependencies from the corrected lock
pip install -r environment/requirements-lock-project-venv.txt

# Verify
python -c "import torch, skimage; print(torch.__version__, skimage.__version__)"
```

## 7. Verification

- Lock file: `environment/requirements-lock-project-venv.txt` (249 lines)
- SHA-256 of lock: see `sha256sum environment/requirements-lock-project-venv.txt`
- Generated from: `./.venv/Scripts/python.exe` via `python -m pip freeze`
- Date: 24 November 2026

## 8. Open items

- GPU model is not recorded anywhere in the repository (no device-name field in any log or checkpoint metadata). Peak VRAM reserved: 1194 MB. This cannot be resolved from repository evidence.
- Contributor identities in `docs/CONTRIBUTIONS.md` remain `TO BE CONFIRMED`.
