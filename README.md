# MedRestore Gen — Conditional Residual Diffusion for Low-Dose CT Restoration

**MedRestore Gen** is a PyTorch research codebase investigating conditional residual diffusion, contour-preserving Sobel losses, and direct-regression baselines for restoring noisy/low-dose chest CT slices while preserving anatomical structures.

> **Privacy & Data Notice:** Raw TCIA medical DICOM images, processed patient tensors, private patient-split manifests, trained model weights, access tokens, and patient-level evaluation logs are **excluded** from this public repository. All source code, model architectures, training/evaluation pipelines, preprocessing, audit scripts, and synthetic unit tests are provided for academic inspection.

---

## 1. Model Architectures (`scripts/phase4/models/`)

| Module / Class | Description |
|---|---|
| `unet.py` (`LightweightUNet`) | 1-channel U-Net backbone with sinusoidal timestep & dose-fraction conditioning (`base_ch=64`, `time_dim=128`). |
| `diffusion.py` (`GaussianDiffusion`) | Forward/reverse DDPM schedule and deterministic 50-step DDIM sampler ($\eta = 0$). |
| `embeddings.py` | Sinusoidal timestep and scalar dose-fraction embeddings. |
| `losses.py` (`ContourLoss`, `StandardL1Loss`) | Sobel gradient-magnitude + directional $(g_x, g_y)$ contour loss and L1 intensity loss. |
| `variants.py` (`ModelA_ConditionalDDPM`, `ModelB_ResidualDiffusion`, `ModelC_ResidualContourDiffusion`, `BaselineP2_DirectRegressionUNet`) | Full-image conditional DDPM (**Model A**), residual diffusion (**Model B**), residual diffusion + Sobel contour loss (**Model C**, $\lambda \in \{0.00, 0.05, 0.10, 0.20\}$), and direct L1 U-Net regression (**P2** / **P2+Sobel**). |
| `redcnn.py` (`REDCNN`) | Encoder-decoder convolutional residual network baseline (Chen et al., 2017). |

---

## 2. Repository Structure

```text
configs/phase4/              Model architecture, dose-simulation, ablation, and protocol configs
datasets/                    Local dataset placeholder (see datasets/README.md)
docs/                        Contribution and AI-attribution notes
environment/                 Environment notes and pip lock files
scripts/
  phase3b/                   Full-cohort pairing validation and preprocessing
  research_continuation/     Stage 2 / 3a DICOM QA, air-bias check, and TCIA preprocessing
  phase4/
    models/                  U-Net, DDPM/DDIM, RED-CNN, embeddings, losses, model variants
    data/                    Dataset loader, patch sampling, synthetic augmentation, split_loader.py
    training/                Training scripts (A, B, C, P2, P2+Sobel, RED-CNN, NLM, downstream seg)
    evaluation/              Metrics, FCR, test guards/inventory, unified validation & test runners
    analysis/                Checkpoint audits, residual & HU-bias analysis, benchmark comparisons
    audit/                   Protocol integrity, sampler, and provenance verification scripts
    stage3f/                 50-slice manifest builder, checkpoint selector, shared evaluator
    tests/                   Unit and synthetic integration tests
  phase4_18/                 Memorization screen and air-diagnostic scripts
  results_sprint_2026/       5-fold CV evaluation, NPS radial analysis, and outside-body scripts
```

---

## 3. Environment & Dependencies

Lock files and setup notes are located in `environment/`:
- `environment/ENVIRONMENT.md`
- `environment/ENVIRONMENT_PROJECT_VENV.md`
- `environment/requirements-lock-project-venv.txt` (Python 3.12, PyTorch + CUDA, `numpy`, `pandas`, `scipy`, `scikit-image`, `pydicom`, `matplotlib`, `pyyaml`, `pytest`)

---

## 4. Running Synthetic Tests (No Medical Data Required)

All core model architectures, losses, metrics, and synthetic smoke tests run without any patient data:

```bash
# 1. Model A forward/backward/optimizer dry-run (synthetic tensors)
python scripts/phase4/training/_dry_run.py --synthetic

# 2. RED-CNN smoke test (init, 128x128 & 512x512 forward, backward, determinism)
python scripts/phase4/training/test_redcnn_smoke.py

# 3. Synthetic unit test suite
python -m pytest \
  scripts/phase4/tests/test_corrected_metrics.py \
  scripts/phase4/tests/test_fcr_boundary.py \
  scripts/phase4/tests/test_ablation_routing.py \
  scripts/phase4/tests/test_checkpoint_registry.py \
  scripts/phase4/tests/test_paired_and_statistics.py \
  scripts/phase4/tests/test_stage3f_audit_synthetic.py
```

---

## 5. Configuring an Authorized Local Dataset

To run training, preprocessing, or evaluation scripts against an authorized local TCIA `LDCT-and-Projection-Data` copy:

1. Place raw DICOMs in `datasets/raw/` and processed tensors in `datasets/processed/`.
2. Provide your private patient split manifest at `datasets/manifests/patient_split.csv` (columns: `patient_id,split`) or `configs/phase4/local_patient_splits.json`, or set `MEDRESTORE_PATIENT_SPLITS=/path/to/split_file`.
3. `scripts/phase4/data/split_loader.py` dynamically loads `train`, `val`, and `test` patient sets at runtime so test-isolation guards (`scripts/phase4/evaluation/test_guards.py`) remain enforced without storing patient identifiers in public source code.
4. For held-out test runners, configure your local `configs/phase4/test_access_grant.json` and set `MEDRESTORE_TEST_ACCESS_TOKEN`.
