# Contributions — MedRestore Gen

**Status:** identities and per-module ownership are `TO BE CONFIRMED`. No Git repository exists, so commit-level attribution is unavailable.

## 1. Evidence available

- No `.git` directory and no commit history exist in this project.
- No author names, group-member names, or module-ownership declarations were found in reports, configs, or scripts.
- Contribution evidence consists of: phase reports, experiment logs, manifests, checkpoint registry, and task/audit records under `reports/` and `logs/`.

## 2. What cannot be established from available evidence

- Individual author or group-member identities.
- Per-person task assignments or code ownership.
- Percentage contributions.
- Historical sequencing of contributions via commits.

All such items are recorded as `TO BE CONFIRMED` and must be supplied by the project group before submission.

## 3. Retrospective contribution categories (to be populated by the group)

| Category | Evidence source | Status |
|---|---|---|
| Human project decisions and research direction | Phase reports, protocol freeze | TO BE CONFIRMED |
| Dataset preparation and experimental design | `reports/dataset_preparation/data_card.md`, manifests | TO BE CONFIRMED |
| Noise simulation and data generation | `scripts/phase4/simulate_projection_dose.py`, `generate_multidose_dataset.py` | TO BE CONFIRMED |
| Model implementation (A/B/C/P2) | `scripts/phase4/models/`, `scripts/phase4/training/` | TO BE CONFIRMED |
| Evaluation and metrics | `scripts/phase4/evaluation/` | TO BE CONFIRMED |
| Training execution | Training reports and logs | TO BE CONFIRMED |
| Auditing and reconciliation | Phase 4.11–4.16 reports | TO BE CONFIRMED |
| Documentation and packaging | This Phase 4.16 remediation | TO BE CONFIRMED |

## 4. Git-history limitation

- No Git repository exists in the project directory.
- No historical commit-level attribution can be established or recovered.
- Do not initialize Git or fabricate commits to imply history.
- A prospective version-control setup may be recommended separately, but was not performed in this phase.
- Existing reports, logs, manifests, and task records can support retrospective contribution descriptions at the module/phase level, but not per-commit attribution.

## 5. Required before submission

- Group members to provide names, roles, and module ownership.
- Confirm which code modules and phases each member owned.
- Decide on a future version-control workflow for any continuation of the project.