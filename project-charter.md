# Project charter

- **Project title:** Predicting Customer Turnover for Mint Smartwash Subscription Plans
- **Intended user/team:** Mint Smartwash management (retention decisions)
- **Practical question or decision:** Which Unlimited Wash Club members are at
  high risk of cancelling in the next 30 days, and which should receive a
  retention intervention? Based on wash frequency, membership tier, and
  subscription tenure.
- **Project boundary:** One Mint Smartwash location; synthetic member records;
  single 30-day cancellation window; 3 features.
- **What is outside scope:** Weather data, multi-location analysis, multi-car
  family discounts, production deployment, live scoring.
- **Shared inputs:** None shared across courses — AIDA 1141 is the only enrolled
  course. 
- **Course contributions:** AIDA 1141 only — full pipeline: data generator →
  baseline + logistic regression → evaluation vs. baseline → ranked risk list
  and recommendation.
- **Proposal status:** Approved as submitted (see README.md).
- **Plan updates:** Feature wording standardised to "wash frequency, membership
  tier, subscription tenure." Evaluation primary metric set to recall (with
  confusion matrix), since accuracy misleads on imbalanced churn data.
- **Target finish:** End of Week 15 (final package due Dec 7, 2026; present
  Week 14/15 per D2L schedule).

proposed solution: 
### Alternative Methods Considered
I chose Logistic Regression over Random Forests because it provides highly interpretable coefficients, which is crucial for explaining *why* a member is flagged. We also compare against a simple heuristic baseline: ranking members strictly by lowest wash frequency.