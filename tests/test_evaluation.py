import pandas as pd
import pytest

from src.evaluation import summarize_predictions


def test_review_metrics_use_scores_and_break_ties_by_transaction_id():
    frame = pd.DataFrame({"TransactionID": [3, 2, 1, 4], "isFraud": [0, 0, 1, 1],
                          "score": [0.1, 0.9, 0.9, 0.8]})
    metrics = summarize_predictions(frame, review_fraction=0.25)
    assert metrics["reviewed"] == 1
    assert metrics["review_precision"] == 1
    assert metrics["review_recall"] == 0.5
    assert metrics["roc_auc"] == 0.625


def test_duplicate_prediction_ids_fail():
    frame = pd.DataFrame({"TransactionID": [1, 1], "isFraud": [0, 1], "score": [0.1, 0.9]})
    with pytest.raises(ValueError, match="transaction ID"):
        summarize_predictions(frame)
