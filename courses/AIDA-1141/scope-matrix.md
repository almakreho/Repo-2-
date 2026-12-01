
## Functional requirements — AIDA 1141

**Out of scope:** weather, multi-location, multi-car discounts, production deployment, per-member calibrated probabilities, real member data (until privacy approval).

| ID | Functional Requirement | Test / Verification | Evidence |
|----|------------------------|---------------------|----------|
| FR1 | Generate 2,000 synthetic records | Check row count equals 2000 | generate_data_run.txt |
| FR2 | Split data 70/30 | Check test set shape (600, X) | train_run.txt |
| FR3 | Train a logistic regression model | Check model coefficients print | train_run.txt |
| FR4 | Calculate baseline accuracy | Verify baseline is 85.7% | model_comparison.txt |
| FR5 | Calculate ROC-AUC | Verify AUC is ~0.747 | validation_report.txt |
| FR6 | Output at-risk CSV | Check file exists and has rows | at_risk_members.csv |
| FR7 | Test multiple flag rates (10-40%) | Check validation report tables | validation_report.txt |
| FR8 | Evaluate precision and recall | Verify precision @ top-20% is 0.317 | validation_report.txt |
| FR9 | Include Member IDs in output | Open CSV and verify ID column | at_risk_members.csv |
| FR10 | Output a ranked list | Verify risk_score column sorts descending | at_risk_members.csv |
