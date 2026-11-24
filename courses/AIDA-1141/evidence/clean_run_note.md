# Clean-run note

## Commands run
- `python courses/AIDA-1141/src/generate_data.py`
- `python courses/AIDA-1141/src/train_model.py`
- `python courses/AIDA-1141/src/validate_model.py`

## Observed
- 30-day churn rate: 14.250% (seed=42)
- ROC-AUC ≈ 0.747; recall@top-20% ≈ 0.451 (5-split mean)
- `model_comparison.txt` reports a 14.333% test-split churn rate; dataset rate is 14.250%.

## Result
PASS — outputs reproduce the recorded metrics; no `(target ~12%)` label remains.

## Privacy check
- Secret scan (password/api_key/secret/token/connection_string): no matches.
- Input data: synthetic, self-generated; no personal or restricted records.
- Repository: private.
