
## Functional requirements — AIDA 1141

What the solution must do (traceable to `src/` and `evidence/`):

| ID | Requirement | Evidence | Status |
|---|---|---|---|
| FR1 | Generate a reproducible synthetic member dataset with a documented data-generating process and fixed seed. | `src/generate_data.py`; `evidence/generate_data_run.txt` (seed=42; observed 14.25% churn) | Met |
| FR2 | Train a baseline ("everyone stays") and a logistic-regression churn model on the same data. | `src/train_model.py`; `evidence/model_comparison.txt` | Met |
| FR3 | Evaluate the model against the baseline using metrics appropriate to imbalanced data (recall, precision, confusion matrix, ROC-AUC), not accuracy alone. | `evidence/model_comparison.txt`; `evidence/validation_report.txt` | Met |
| FR4 | Output a ranked at-risk member list a manager could use for targeted retention. | `evidence/at_risk_members.csv` | Met |
| FR5 | Test stability across multiple train/test splits and sensitivity across flag rates (10–40%). | `src/validate_model.py`; `evidence/validation_notes.md` | Met |
| FR6 | Document failure cases, limitations, and a responsible next step. | `evidence/validation_notes.md`; `presentation/presentation-outline.md` | Met |
| FR7 | Provide a reproducible run from raw input to ranked output with a recorded clean-run note. | `evidence/clean_run_note.md` | Met |

**Out of scope:** weather, multi-location, multi-car discounts, production deployment, per-member calibrated probabilities, real member data (until privacy approval).
