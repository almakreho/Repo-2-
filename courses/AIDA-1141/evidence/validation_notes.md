# Week 12 — Validation notes

**Project:** Predicting Customer Turnover for Mint Smartwash Subscription Plans
**Author:** Alma Kreho (000342150) — AIDA 1141

## What was checked
1. **Sensitivity** — recall/precision at flag rates 10%, 20%, 30%, 40%.
2. **Stability** — the same pipeline re-run across 5 random train/test splits.
3. **Failure analysis** — concrete false positives and false negatives.

Full output: `validation_report.txt`.

## Results

### Stability (the key claim)
| Metric | Mean | SD |
|---|---|---|
| ROC-AUC | 0.747 | 0.016 |
| Recall @ top 20% | 0.451 | 0.032 |

Across 5 splits, ROC-AUC stayed in 0.725–0.769 and recall@20 in
0.395–0.488. The result is **not an artifact of one lucky split**.

### Sensitivity (precision/recall trade-off)
| Flag rate | Recall | Precision | TP | FP |
|---|---|---|---|---|
| 10% | 0.267 | 0.383 | 23 | 37 |
| 20% | 0.442 | 0.317 | 38 | 82 |
| 30% | 0.605 | 0.289 | 52 | 128 |
| 40% | 0.721 | 0.258 | 62 | 178 |
Sensitivity table uses the seed-42 split; the stability row reports the mean across 5 splits (0.451). The single-split value falls inside the 0.395–0.488 range.
Recall rises and precision falls with the flag rate, as expected. At every
rate, **precision exceeds the 14.25% base rate**, so flagging always beats
random targeting. Top-20% is a defensible default: catches ~44% of churners
at ~1-in-3 precision, and a manager can move along the curve to match
retention capacity.

## What the evidence supports
- The model **ranks cancellation risk meaningfully above chance** (AUC ~0.75).
- The ranking is **stable across splits** (sd 0.016).
- Flagging the riskiest 20% **more than doubles (2.2×)** the hit rate over random
  selection (31.7% vs 14.25%).
- Wash frequency and tenure are the dominant signals; fee tier is weak.

## What the evidence does NOT support
- It does **not** show the model would work on real Mint Smartwash members.
  The data is synthetic: the model recovers the relationships planted in the
  generator, so this validates the **method**, not real-world behaviour.
- It does **not** support per-member certainty. Probabilities cluster near
  0.3–0.55; the output is a ranking, not a calibrated probability of any one
  member cancelling.
- Precision ~0.32 means **about two-thirds of flagged members would not have
  cancelled** — acceptable for a low-cost incentive, but not for an expensive
  or irreversible action.

## Failure examples and what they reveal
- **False positives** (flagged, but stayed): very low wash frequency
  (0.9–1.1) and short tenure (2–4 months) — the expected high-risk profile —
  yet they stayed. Low usage does not guarantee churn; some members are simply
  infrequent washers who retain the membership.
- **False negatives** (low risk, but cancelled): several had **high** wash
  frequency (6.9–10.1) or long tenure (25 months) and still cancelled. Churn
  is not driven only by usage decline — **external events** (relocation,
  vehicle loss), which the 3 features cannot see, cause churn the model misses.

## Changes made after checking
- Added evaluation **at a decision-relevant threshold** (top-20% by risk)
  after the 0.5-threshold run showed recall 0.035 despite correct signal —
  0.5 was a misleading operating point for a 14.25% base rate.
- Added **ROC-AUC** to measure ranking quality independent of threshold.
- Added **multi-seed stability** and **failure analysis** to test whether the
  result generalizes beyond one split.

## Limitations to carry into the final report
- Synthetic data: method validity, not real behaviour.
- Three features only; no weather, life events, or multi-car discounts.
- One location, one 30-day window.
- Ranking, not calibrated probability; precision ~0.32 at top-20%.

### Interpreting False Negatives
The model missed some cancellations. Because the synthetic data generator only includes wash frequency, tenure, and monthly fee, the model cannot account for external churn drivers (e.g., moving away). This is a limitation of the feature set, not the model itself.
