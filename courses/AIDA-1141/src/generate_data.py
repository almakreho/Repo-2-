"""
generate_data.py — Synthetic member data for the Mint Smartwash churn project.

AIDA 1141 Final Professional Project — Alma Kreho (000342150)
"""

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

SEED = 42
N_MEMBERS = 2000
BASE_CHURN_RATE = 0.12
LOGIT_INTERCEPT = 0.2
BETA_WASH_FREQUENCY = -0.45
BETA_TENURE_MONTHS = -0.04
BETA_MONTHLY_FEE = 0.01
LOGIT_NOISE_SD = 0.9

TIERS = {"Basic": 29.99, "Plus": 39.99, "Premium": 49.99}
AS_OF_DATE = date(2026, 11, 1)
OUTPUT_PATH = os.path.join("courses", "AIDA-1141", "data", "mint_smartwash_synthetic.csv")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_members(n_members, rng):
    wash_frequency = rng.gamma(shape=4.0, scale=1.0, size=n_members)
    wash_frequency = np.clip(wash_frequency, 0.0, 30.0)
    avg_days_between_washes = 30.0 / np.maximum(wash_frequency, 0.5)
    avg_days_between_washes *= rng.normal(1.0, 0.08, size=n_members)
    tenure_months = rng.integers(1, 49, size=n_members)
    tier_names = list(TIERS.keys())
    tier_probs = [0.5, 0.3, 0.2]
    membership_tier = rng.choice(tier_names, size=n_members, p=tier_probs)
    monthly_fee = np.array([TIERS[t] for t in membership_tier])
    logit = (LOGIT_INTERCEPT
             + BETA_WASH_FREQUENCY * wash_frequency
             + BETA_TENURE_MONTHS * tenure_months
             + BETA_MONTHLY_FEE * monthly_fee
             + rng.normal(0.0, LOGIT_NOISE_SD, size=n_members))
    churn_prob = sigmoid(logit)
    cancelled_30d = rng.binomial(1, churn_prob).astype(int)
    sign_up_dates = [AS_OF_DATE - timedelta(days=int(30 * t)) for t in tenure_months]
    df = pd.DataFrame({
        "member_id": [f"M{i:05d}" for i in range(1, n_members + 1)],
        "wash_frequency": np.round(wash_frequency, 2),
        "avg_days_between_washes": np.round(avg_days_between_washes, 2),
        "sign_up_date": sign_up_dates,
        "tenure_months": tenure_months.astype(int),
        "membership_tier": membership_tier,
        "monthly_fee": monthly_fee,
        "cancelled_30d": cancelled_30d,
    })
    return df


def main():
    rng = np.random.default_rng(SEED)
    df = generate_members(N_MEMBERS, rng)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    observed_rate = df["cancelled_30d"].mean()
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")
    print(f"Observed 30-day churn rate: {observed_rate:.3%} (target ~{BASE_CHURN_RATE:.0%})")
    print("\nClass balance:")
    print(df["cancelled_30d"].value_counts(normalize=True).rename("share"))
    print("\nChurn rate by tier:")
    print(df.groupby("membership_tier")["cancelled_30d"].mean().round(3))
    print("\nMean wash_frequency by outcome:")
    print(df.groupby("cancelled_30d")["wash_frequency"].mean().round(2))
    print("\nMean tenure_months by outcome:")
    print(df.groupby("cancelled_30d")["tenure_months"].mean().round(2))


if __name__ == "__main__":
    main()
