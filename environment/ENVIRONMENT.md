# Environment and Reproducibility Setup — MedRestore Gen

## 1. Purpose

This document records the software environment used to develop and execute the MedRestore Gen
experiments. It is a **snapshot of an environment that was used**, not a fully tested portable
installation specification. A clean-environment reproduction has **not** been tested in this phase.

## 2. Operating system and architecture

- Operating system: Windows 10 (10.0.19045, SP0)
- Architecture: AMD64 (x86_64)
- Processor: Intel64 Family 6 Model 158 Stepping 13
- Python interpreter: CPython 3.12.10 (`tags/v3.12.10`)
- Python executable (audit host): `C:\Users\ULTRAPC\AppData\Local\Programs\Python\Python312\python.exe`

## 3. GPU / CUDA

- PyTorch: 2.12.1+cu126
- CUDA available: True
- CUDA version (PyTorch build): 12.6
- cuDNN version: 91002
- Device count: 1
- Device name: NVIDIA GeForce GTX 1060 6GB

Hardware assumption: training and inference were performed on a single NVIDIA GPU with at least
6 GB VRAM. Mixed precision and checkpointing were used to fit GPU memory; see project reports
for per-model training details. GPU hours actually consumed are **not** documented in the available
reports (open item).

## 4. Relevant library versions (selected)

| Library | Version |
|---|---|
| torch | 2.12.1+cu126 |
| torchvision | 0.27.1+cu126 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |
| matplotlib | 3.11.1 |
| Pillow | 12.2.0 |
| opencv-python / opencv-contrib-python | 5.0.0.93 |
| pydicom | 3.0.2 |
| h5py | 3.16.0 |
| tqdm | 4.70.1 |

Libraries referenced by Fiche 04 resources but **not** installed in this environment:
- `scikit-image` (not installed; Radon/FBP noise simulation in this project uses other code paths — verify before relying on it).
- `monai` (not installed).

The complete 244-package snapshot is in `environment/requirements-lock-windows.txt`.

## 5. Full package snapshot

File: `environment/requirements-lock-windows.txt` (244 lines, generated via `pip freeze` from the
active Python 3.12 environment on 24 November 2026). This is a verbatim environment snapshot.

## 6. Snapshot vs. portable specification

- **Snapshot (this document + lock file):** records what was installed on the development machine.
  It may include packages unrelated to MedRestore Gen and OS-specific wheels.
- **Portable specification (not provided):** a minimal, tested dependency set with version ranges
  and a verified clean-environment install. Producing one requires a clean-environment test that
  has **not** been performed.

Do not treat the lock file as proof that a fresh install will reproduce the experiments.

## 7. Setup instructions (documentation only — not executed here)

1. Install Python 3.12 (64-bit) on Windows.
2. Create a virtual environment:
   `python -m venv .venv`
3. Activate it:
   `.venv\Scripts\activate`
4. Install dependencies from the snapshot:
   `pip install -r environment/requirements-lock-windows.txt`
   (or install the subset you need; the snapshot is not minimal).
5. Verify PyTorch/CUDA:
   `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
6. Obtain the dataset (see README.md §Dataset) and configure local paths. Do not commit raw DICOM
   or credentials.

## 8. Dataset and path configuration

Raw CT data (TCIA LDCT-and-Projection-Data, Siemens chest subset) is **not** included in this
repository and is subject to the TCIA usage agreement. Configure local data roots in your own
environment; do not hard-code private paths in committed files. See `reports/dataset_preparation/data_card.md`.

## 9. Reproducibility notes

- Frozen protocol SHA-256: `1ccdaaeab2d84c945bffef768b7d2fa1bfe452133a21aa94d7cde8a53010d1a0`
  (`configs/phase4/frozen_evaluation_protocol.json`).
- Patient split SHA-256: `dcf5ac6717399c1ddcf148e2e5baa2ca622407a00759f4398253204c9f6ab787`.
- Dataset manifest SHA-256: `ba41200fbb1fb49f293b9aa267f2901306debf0eae5413e3b095a4dcfea12cf8`.
- Checkpoint registry: 22 entries; verify with
  `python -c "import sys; sys.path.insert(0,'scripts/phase4/evaluation'); import checkpoint_registry as c; print(c.verify_registry_hashes())"`.
- No Git repository exists; see `docs/CONTRIBUTIONS.md` and the Phase 4.16 report for the
  historical-evidence limitation.

## 10. Known gaps

- `scikit-image` and `MONAI` are not installed; Fiche 04 mentions them as resources but the
  project does not depend on them in the recorded environment.
- GPU hours consumed are not documented.
- Clean-environment install has not been tested.
