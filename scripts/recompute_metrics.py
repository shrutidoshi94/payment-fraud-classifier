"""Audit saved ROC-AUC and average precision from a prediction CSV.

Run from the repository root with:
    python scripts/recompute_metrics.py artifacts/001_logistic_regression/fold_1_predictions.csv
"""

import argparse

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main(path: str) -> None:
    frame = pd.read_csv(path)
    label_col, score_col = next(
        (pair for pair in (("isFraud", "score"), ("y_true", "y_score"))
         if set(pair).issubset(frame.columns)),
        (None, None),
    )
    if label_col is None:
        raise ValueError("Prediction CSV needs isFraud/score or y_true/y_score columns.")
    labels, scores = frame[label_col], frame[score_col]
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("Both binary classes must be present and labels must be complete.")
    if not scores.between(0, 1).all():
        raise ValueError("All scores must be in [0, 1].")
    if "TransactionID" in frame and (
        frame.TransactionID.isna().any() or not frame.TransactionID.is_unique
    ):
        raise ValueError("Transaction IDs must be present and unique.")
    print(f"rows={len(frame)} fraud_rate={labels.mean():.8f}")
    print(f"Average precision={average_precision_score(labels, scores):.8f}")
    print(f"ROC-AUC={roc_auc_score(labels, scores):.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    main(parser.parse_args().predictions)
