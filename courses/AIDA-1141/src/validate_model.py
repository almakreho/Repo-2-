
"""
validate_model.py — Sensitivity and failure analysis for the churn model.

AIDA 1141 Final Professional Project — Alma Kreho (000342150)

WEEK 12 VALIDATION
1. Sensitivity: recall/precision at flag rates 10%, 20%, 30%, 40%.
2. Stability: repeat the split with 5 different random states; report the
   spread in ROC-AUC and top-20% recall (is the result a fluke of one split?).
3. Failure examples: high-risk members who stayed, low-risk who cancelled.
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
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
TEST_SIZE = 0.30


def fit_and_proba(X_train, X_test, y_train, seed):
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    model = LogisticRegression(random_state=seed, max_iter=1000)
    model.fit(Xtr, y_train)
    return model, model.predict_proba(Xte)[:, 1], Xte


def at_rate(y_true, proba, rate):
    cutoff = pd.Series(proba).quantile(1 - rate)
    pred = (proba >= cutoff).astype(int)
    return (
        rate,
        recall_score(y_true, pred, zero_division=0),
        precision_score(y_true, pred, zero_division=0),
    )


def main():
    os.makedirs(EVIDENCE_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    X, y = df[FEATURES].copy(), df[TARGET].copy()
    
    # ADDED: Grab IDs for the failure analysis
    ids = df[ID_COLUMN].copy()

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    # --- 1. Sensitivity at different flag rates (primary split) -----------
    # UPDATED: Include `ids` in the split
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids, test_size=TEST_SIZE, random_state=42, stratify=y
    )
    model, proba, _ = fit_and_proba(X_train, X_test, y_train, 42)
    auc = roc_auc_score(y_test, proba)

    out("=" * 70)
    out("WEEK 12 VALIDATION")
    out("=" * 70)
    out(f"Primary split ROC-AUC: {auc:.3f}")
    out("\n1. SENSITIVITY — flag rate vs. recall/precision")
    out(f"{'flag_rate':>10} {'recall':>8} {'precision':>10} {'TP':>5} {'FP':>5}")
    for rate in [0.10, 0.20, 0.30, 0.40]:
        r, rec, prec = at_rate(y_test, proba, rate)
        cutoff = pd.Series(proba).quantile(1 - rate)
        pred = (proba >= cutoff).astype(int)
        tp = int(((pred == 1) & (y_test.values == 1)).sum())
        fp = int(((pred == 1) & (y_test.values == 0)).sum())
        out(f"{r:>10.0%} {rec:>8.3f} {prec:>10.3f} {tp:>5d} {fp:>5d}")

    # --- 2. Stability across random seeds ---------------------------------
    out("\n2. STABILITY — 5 different splits (test_size=0.30)")
    out(f"{'seed':>6} {'roc_auc':>10} {'recall@20%':>12} {'prec@20%':>10}")
    aucs, recalls = [], []
    for seed in [1, 7, 42, 101, 2026]:
        # UPDATED: Include `ids` in the stability splits as well
        Xtr, Xte, ytr, yte, ids_tr, ids_te = train_test_split(
            X, y, ids, test_size=TEST_SIZE, random_state=seed, stratify=y
        )
        _, p, _ = fit_and_proba(Xtr, Xte, ytr, seed)
        a = roc_auc_score(yte, p)
        _, rec, prec = at_rate(yte, p, 0.20)
        aucs.append(a)
        recalls.append(rec)
        out(f"{seed:>6} {a:>10.3f} {rec:>12.3f} {prec:>10.3f}")
    out(f"\nROC-AUC   mean {np.mean(aucs):.3f}  sd {np.std(aucs):.3f}")
    out(f"Recall@20 mean {np.mean(recalls):.3f}  sd {np.std(recalls):.3f}")

    # --- 3. Failure examples ----------------------------------------------
    out("\n3. FAILURE EXAMPLES")
    test_df = X_test.copy()
    
    # ADDED: Insert the Member IDs into the test dataframe so we can see who they are
    test_df.insert(0, ID_COLUMN, ids_test.values) 
    
    test_df["actual"] = y_test.values
    test_df["proba"] = proba

    # High-risk but stayed
    fp_case = (
        test_df[(test_df["actual"] == 0)]
        .sort_values("proba", ascending=False)
        .head(3)
    )
    # Low-risk but cancelled
    fn_case = (
        test_df[(test_df["actual"] == 1)]
        .sort_values("proba", ascending=True)
        .head(3)
    )
    out("\nHigh predicted risk but did NOT cancel (false positives):")
    out(fp_case.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out("\nLow predicted risk but DID cancel (false negatives):")
    out(fn_case.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    path = os.path.join(EVIDENCE_DIR, "validation_report.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved validation report to {path}")


if __name__ == "__main__":
    main()