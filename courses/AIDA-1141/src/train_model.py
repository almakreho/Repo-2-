"""
train_model.py — Baseline + logistic regression for Mint Smartwash churn.

AIDA 1141 Final Professional Project — Alma Kreho (000342150)

PURPOSE
    Train and evaluate a 30-day cancellation classifier on the synthetic
    member dataset. Establish a naive "everyone stays" baseline, then fit a
    logistic regression on three features, and compare them on accuracy AND
    recall (recall is the metric that matters for the retention decision).

METHOD
    - Load courses/AIDA-1141/data/mint_smartwash_synthetic.csv
    - Stratified 70/30 train/test split (fixed random_state for reproducibility)
    - Baseline: predict "stays" (0) for every test member
    - Model: LogisticRegression (scaled features) on wash_frequency,
      tenure_months, monthly_fee
    - Evaluate: confusion matrix, accuracy, precision, recall, F1 for both
    - Save ranked at-risk list (test members, sorted by predicted churn prob)

OUTPUT
    courses/AIDA-1141/evidence/model_comparison.txt  (console table saved)
    courses/AIDA-1141/evidence/at_risk_members.csv    (ranked list, test set)

USAGE
    python courses/AIDA-1141/src/train_model.py
"""

import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(
    "courses", "AIDA-1141", "data", "mint_smartwash_synthetic.csv"
)
EVIDENCE_DIR = os.path.join("courses", "AIDA-1141", "evidence")

FEATURES = ["wash_frequency", "tenure_months", "monthly_fee"]
TARGET = "cancelled_30d"
RANDOM_STATE = 42
TEST_SIZE = 0.30


def evaluate(y_true, y_pred, label):
    """Return a dict of metrics and the confusion matrix for one model."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": label,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def main():
    os.makedirs(EVIDENCE_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # --- Baseline: everyone stays (predict 0 for all) ---------------------
    baseline_pred = [0] * len(y_test)
    baseline_metrics = evaluate(y_test, baseline_pred, "Baseline (all stay)")

    # --- Logistic regression ----------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    model_pred = model.predict(X_test_scaled)
    model_proba = model.predict_proba(X_test_scaled)[:, 1]
    model_metrics = evaluate(y_test, model_pred, "Logistic regression")

    # --- Comparison table --------------------------------------------------
    results = pd.DataFrame([baseline_metrics, model_metrics])
    display_cols = ["model", "accuracy", "precision", "recall", "f1",
                    "TP", "FP", "TN", "FN"]
    results = results[display_cols]

    print("=" * 78)
    print("MODEL COMPARISON — test set")
    print(f"Train rows: {len(y_train)}, Test rows: {len(y_test)}")
    print(f"Test churn rate: {y_test.mean():.3%}")
    print("=" * 78)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nInterpretation:")
    print(f"  Baseline catches {baseline_metrics['TP']} at-risk members "
          f"(recall {baseline_metrics['recall']:.2f}) but scores "
          f"{baseline_metrics['accuracy']:.2f} accuracy — accuracy is misleading here.")
    print(f"  Model catches {model_metrics['TP']} at-risk members "
          f"(recall {model_metrics['recall']:.2f}) with "
          f"{model_metrics['accuracy']:.2f} accuracy.")

    # --- Feature coefficients (interpretability) --------------------------
    print("\nFeature coefficients (on scaled features):")
    for name, coef in zip(FEATURES, model.coef_[0]):
        print(f"  {name:>18}: {coef:+.3f}")

    # --- Save comparison table --------------------------------------------
    comparison_path = os.path.join(EVIDENCE_DIR, "model_comparison.txt")
    with open(comparison_path, "w") as f:
        f.write("MODEL COMPARISON — test set\n")
        f.write(f"Train rows: {len(y_train)}, Test rows: {len(y_test)}\n")
        f.write(f"Test churn rate: {y_test.mean():.3%}\n\n")
        f.write(results.to_string(index=False) + "\n\n")
        f.write("Feature coefficients (scaled):\n")
        for name, coef in zip(FEATURES, model.coef_[0]):
            f.write(f"  {name:>18}: {coef:+.3f}\n")
    print(f"\nSaved comparison to {comparison_path}")

    # --- Ranked at-risk list (test set) -----------------------------------
    at_risk = X_test.copy()
    at_risk["actual_cancelled_30d"] = y_test.values
    at_risk["predicted_churn_prob"] = model_proba.round(4)
    at_risk = at_risk.sort_values("predicted_churn_prob", ascending=False)

    risk_path = os.path.join(EVIDENCE_DIR, "at_risk_members.csv")
    at_risk.to_csv(risk_path, index=False)
    print(f"Saved {len(at_risk)} ranked members to {risk_path}")
    print("\nTop 5 at-risk members (test set):")
    print(at_risk.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
