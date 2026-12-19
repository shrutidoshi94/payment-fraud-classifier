"""Metrics and review-budget checks shared by experiment notebooks."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def checked_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Validate a labeled prediction table before calculating any metric."""
    required = {"TransactionID", "isFraud", "score"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Missing prediction columns: {required - set(predictions.columns)}")
    if predictions.TransactionID.isna().any() or not predictions.TransactionID.is_unique:
        raise ValueError("Predictions must have one row per nonmissing transaction ID.")
    if predictions.isFraud.isna().any() or set(predictions.isFraud.unique()) != {0, 1}:
        raise ValueError("Evaluation requires binary labels with both classes present.")
    if not np.isfinite(predictions.score).all() or not predictions.score.between(0, 1).all():
        raise ValueError("Scores must be finite values between zero and one.")
    return predictions


def summarize_predictions(predictions: pd.DataFrame, review_fraction: float = 0.01) -> dict:
    """Measure ranking, probability error, and fraud caught under a fixed review budget."""
    if not 0 < review_fraction <= 1:
        raise ValueError("Review fraction must be in (0, 1].")
    frame = checked_predictions(predictions)
    labels, scores = frame.isFraud, frame.score
    budget = max(1, int(np.ceil(len(frame) * review_fraction)))
    reviewed = frame.sort_values(["score", "TransactionID"], ascending=[False, True]).head(budget)
    caught = int(reviewed.isFraud.sum())
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "brier": brier_score_loss(labels, scores),
        "prevalence": float(labels.mean()),
        "reviewed": budget,
        "review_precision": caught / budget,
        "review_recall": caught / int(labels.sum()),
    }


def choose_cost_threshold(predictions: pd.DataFrame, review_cost: float, missed_fraud_cost: float) -> float:
    """Choose a threshold on development predictions with tied scores handled as a group."""
    if review_cost <= 0 or missed_fraud_cost <= 0:
        raise ValueError("Costs must be positive.")
    frame = checked_predictions(predictions)
    groups = frame.groupby("score", sort=True).isFraud.agg(["size", "sum"]).iloc[::-1]
    costs = review_cost * groups["size"].cumsum() + missed_fraud_cost * (
        frame.isFraud.sum() - groups["sum"].cumsum()
    )
    no_review_cost = missed_fraud_cost * frame.isFraud.sum()
    if no_review_cost <= costs.min():
        return float("inf")
    return float(costs.idxmin())


def decision_counts(predictions: pd.DataFrame, threshold: float) -> dict:
    """Count the decisions at a threshold already selected on earlier data."""
    frame = checked_predictions(predictions)
    flagged, fraud = frame.score.ge(threshold), frame.isFraud.eq(1)
    return {
        "true_positive": int((flagged & fraud).sum()),
        "false_positive": int((flagged & ~fraud).sum()),
        "false_negative": int((~flagged & fraud).sum()),
        "true_negative": int((~flagged & ~fraud).sum()),
    }
