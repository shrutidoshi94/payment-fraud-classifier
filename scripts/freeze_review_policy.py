"""Choose calibration and a review threshold using two chronological development folds.

Run from the repository root:
    python -m scripts.freeze_review_policy FIRST_FOLD.csv SECOND_FOLD.csv
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.evaluation import checked_predictions, choose_cost_threshold
from src.splits import project_splits


def log_odds(scores: pd.Series) -> np.ndarray:
    probabilities = np.clip(scores.to_numpy(), 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities)).reshape(-1, 1)


def freeze_policy(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    """Fit a sigmoid on the earlier fold and keep it if Brier loss improves later."""
    first, second = checked_predictions(first), checked_predictions(second).copy()
    if not set(first.TransactionID).isdisjoint(second.TransactionID):
        raise ValueError("Development predictions must come from disjoint validation windows.")
    model = LogisticRegression(random_state=42).fit(log_odds(first.score), first.isFraud)
    mapped = model.predict_proba(log_odds(second.score))[:, 1]
    raw_loss = brier_score_loss(second.isFraud, second.score)
    mapped_loss = brier_score_loss(second.isFraud, mapped)
    use_calibration = mapped_loss < raw_loss
    if use_calibration:
        second["score"] = mapped
    return {
        "use_calibration": bool(use_calibration),
        "coef": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0]),
        "threshold": str(choose_cost_threshold(second, review_cost=1, missed_fraud_cost=25)),
        "development_raw_brier": raw_loss,
        "development_calibrated_brier": mapped_loss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier_fold")
    parser.add_argument("later_fold")
    parser.add_argument("--transactions", default="ieee-fraud-detection-data/train_transaction.csv")
    arguments = parser.parse_args()
    first = pd.read_csv(arguments.earlier_fold)
    second = pd.read_csv(arguments.later_fold)
    metadata = pd.read_csv(arguments.transactions, usecols=["TransactionID", "TransactionDT"])
    folds = project_splits(metadata)
    for name, predictions in (("dev_1", first), ("dev_2", second)):
        ids = metadata.loc[folds[name][1], "TransactionID"]
        if set(ids) != set(predictions.TransactionID):
            raise ValueError(f"Predictions do not match the transaction IDs in {name}.")
    print(json.dumps(freeze_policy(first, second)))
