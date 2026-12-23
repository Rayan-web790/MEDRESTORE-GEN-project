# Local Dataset Directory (Not Included in Repository)

Medical DICOM images, processed patient tensors, and private patient-level manifests are excluded from this repository to comply with TCIA data usage terms and patient privacy requirements.

To run dataset-dependent scripts locally, place your local data in:

- `datasets/raw/` — Raw TCIA LDCT-and-Projection-Data DICOM files (Siemens thoracic subset).
- `datasets/manifests/` — Local `patient_split.csv`, `train_pairs.csv`, `val_pairs.csv`, and `test_pairs.csv` manifests.
- `datasets/processed/` — Generated `.pt` tensor shards and multidose simulation outputs.

All model architecture, loss, and synthetic-data unit tests run without requiring real patient data.
