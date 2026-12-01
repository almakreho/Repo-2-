"""
train_model.py — Baseline + logistic regression for Mint Smartwash churn.

AIDA 1141 Final Professional Project — Alma Kreho (000342150)

Evaluates a 30-day cancellation classifier on the synthetic member dataset:
- naive "everyone stays" baseline
- logistic regression on wash_frequency, tenure_months, monthly_fee
- metrics at default 0.5 threshold AND at a decision-relevant threshold
  (top-20% flagged by risk, as a manager would use a ranked list)
- ROC-AUC to measure ranking quality independent of threshold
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
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("courses", "AIDA-1141", "data", "mint_smartwash_synthetic.csv")
EVIDENCE_DIR = os.path.join("courses", "AIDA-1141", "evidence")
FEATURES = ["wash_frequency", "tenure_months", "monthly_fee"]
TARGET = "cancelled_30d"
ID_COLUMN = "member_id"  # <--- ADDED THIS
RANDOM_STATE = 42
TEST_SIZE = 0.30
TOP_FRACTION = 0.20  # flag the riskiest 20% of the test set


def metrics_at(y_true, y_pred, label):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": label,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def main():
    os.makedirs(EVIDENCE_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES].copy(), df[TARGET].copy()
    
    # ADDED: Save the IDs so we can output them later
    ids = df[ID_COLUMN].copy()

    # UPDATED: Added `ids` to the train_test_split
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Baseline: everyone stays
    baseline_pred = [0] * len(y_test)
    baseline_metrics = metrics_at(y_test, baseline_pred, "Baseline (all stay)")

    # Logistic regression
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X_train_s, y_train)
    proba = model.predict_proba(X_test_s)[:, 1]

    # Threshold 1: default 0.5
    pred_05 = (proba >= 0.5).astype(int)
    m05 = metrics_at(y_test, pred_05, "LR @ 0.50")

    # Threshold 2: flag top-20% by risk (decision-relevant)
    cutoff = pd.Series(proba).quantile(1 - TOP_FRACTION)
    pred_top = (proba >= cutoff).astype(int)
    mtop = metrics_at(y_test, pred_top, f"LR @ top {int(TOP_FRACTION*100)}%")

    auc = roc_auc_score(y_test, proba)

    results = pd.DataFrame([baseline_metrics, m05, mtop])[
        ["model", "accuracy", "precision", "recall", "f1", "TP", "FP", "TN", "FN"]
    ]

    print("=" * 82)
    print("MODEL COMPARISON — test set")
    print(f"Train rows: {len(y_train)}, Test rows: {len(y_test)}")
    print(f"Test churn rate: {y_test.mean():.3%}")
    print("=" * 82)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nROC-AUC: {auc:.3f}  (0.5 = random, 1.0 = perfect ranking)")

    print("\nInterpretation:")
    print(f"  Baseline accuracy {baseline_metrics['accuracy']:.2f} but recall "
          f"{baseline_metrics['recall']:.2f} — catches zero churners.")
    print(f"  At 0.5 threshold recall is {m05['recall']:.2f}: probabilities rank "
          f"well but too few cross 0.5.")
    print(f"  Flagging top {int(TOP_FRACTION*100)}% by risk catches "
          f"{mtop['TP']} of {mtop['TP']+mtop['FN']} churners "
          f"(recall {mtop['recall']:.2f}) at precision {mtop['precision']:.2f}.")
    print(f"  ROC-AUC {auc:.3f} shows the ranking carries real signal.")

    print("\nFeature coefficients (scaled):")
    for name, coef in zip(FEATURES, model.coef_[0]):
        print(f"  {name:>18}: {coef:+.3f}")

    # Save outputs
    comparison_path = os.path.join(EVIDENCE_DIR, "model_comparison.txt")
    with open(comparison_path, "w") as f:
        f.write("MODEL COMPARISON — test set\n")
        f.write(f"Train rows: {len(y_train)}, Test rows: {len(y_test)}\n")
        f.write(f"Test churn rate: {y_test.mean():.3%}\n")
        f.write(f"ROC-AUC: {auc:.3f}\n\n")
        f.write(results.to_string(index=False) + "\n\n")
        f.write("Feature coefficients (scaled):\n")
        for name, coef in zip(FEATURES, model.coef_[0]):
            f.write(f"  {name:>18}: {coef:+.3f}\n")
    print(f"\nSaved comparison to {comparison_path}")

    # Ranked at-risk list
    at_risk = X_test.copy()
    
    # ADDED: Insert the Member IDs as the first column
    at_risk.insert(0, ID_COLUMN, ids_test.values) 
    
    at_risk["actual_cancelled_30d"] = y_test.values
    at_risk["predicted_churn_prob"] = proba.round(4)
    at_risk["flagged_top20"] = pred_top
    at_risk = at_risk.sort_values("predicted_churn_prob", ascending=False)
    
    risk_path = os.path.join(EVIDENCE_DIR, "at_risk_members.csv")
    at_risk.to_csv(risk_path, index=False)
    print(f"Saved {len(at_risk)} ranked members to {risk_path}")
    print("\nTop 5 at-risk members:")
    print(at_risk.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
