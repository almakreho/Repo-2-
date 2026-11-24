# Shared data provenance and permissions

For each input used by more than one course, record its name, source, owner, permission or licence, retrieval/version date, record grain, fields needed, cleaning, and known limits. State whether it is synthetic, public, or instructor-approved. Do not put credentials, restricted records, personal information, or source data that cannot be redistributed in this repository.

| Input | Source/owner | Permission/licence | Retrieved/versioned | Record grain and fields | Preparation | Limitations |
|---|---|---|---|---|---|---|
| [Name] | [Source] | [Permission] | [Date/version] | [Details] | [Details] | [Details] |


| Input | Source/owner | Permission/licence | Retrieved/versioned | Record grain and fields | Preparation | Limitations |
|---|---|---|---|---|---|---|
| mint_smartwash_synthetic.csv | Self-authored pandas generator (scripts/generate_data.py), Alma Kreho | Synthetic, self-generated; permitted | As of 2026-11-01; seed=42, version v1 | One row per member; wash_frequency, avg_days_between_washes, sign_up_date/tenure, membership_tier, monthly_fee, cancelled_30d | Generator plants documented churn signal + noise; CSV saved to data/ | Synthetic — reflects planted relationships only, not real behaviour; one location; no weather/life-events | observed 30-day churn 14.25%