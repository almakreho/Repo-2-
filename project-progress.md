# Final-project progress record

| Week / checkpoint | Evidence to prepare | Status | Evidence path or commit | Feedback / next action |
|---|---|---|---|---|
| 6 — scope and feasibility | ... | Ready for feedback | project-charter.md; scope-matrix.md; courses/AIDA-1141/src/generate_data.py; data/mint_smartwash_synthetic.csv (14.25% churn) | Churn rate realistic; signal confirmed in run output. Next: train_model.py |
| 8 — data and evidence plan | ... | Ready for feedback | generate_data.py; data/mint_smartwash_synthetic.csv; model_comparison.txt | Baseline + success metrics defined |
| 10 — working prototype | ... | Ready for feedback | src/train_model.py; evidence/model_comparison.txt; evidence/at_risk_members.csv (ROC-AUC 0.744, top-20% recall 0.44) | Reproducible end-to-end run confirmed |
| 12 — validation and revision | Validation/check results; sensitivity or changed-setting comparison; error/limitation; revisions and what changed. | Ready for feedback | `courses/AIDA-1141/src/validate_model.py`; `courses/AIDA-1141/evidence/validation_report.txt`; `courses/AIDA-1141/evidence/validation_notes.md` (AUC 0.747 sd 0.016; recall@20 0.451 sd 0.032; sensitivity 10–40%; failure cases documented) | Validated: ranking stable across 5 splits, precision beats 14.25% base rate at all flag rates. Revised evaluation to decision threshold + ROC-AUC after 0.5 threshold misled. Next: Week 14 release candidate — organize evidence, clean-run check, presentation outline, peer-review response. |
| 14 — release candidate | Folders; evidence index; peer review response; presentation outline | Not started | | |
| 15 — final handoff | Final package; manifest; D2L submission; presentation | Not started | | |