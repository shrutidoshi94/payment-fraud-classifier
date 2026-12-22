import pandas as pd
import pytest

from src.evaluation import choose_cost_threshold, decision_counts, summarize_predictions


def test_review_metrics_use_scores_and_break_ties_by_transaction_id():
    frame = pd.DataFrame({"TransactionID": [3, 2, 1, 4], "isFraud": [0, 0, 1, 1],
                          "score": [0.1, 0.9, 0.9, 0.8]})
    metrics = summarize_predictions(frame, review_fraction=0.25)
    assert metrics["reviewed"] == 1
    assert metrics["review_precision"] == 1
    assert metrics["review_recall"] == 0.5
    assert metrics["roc_auc"] == 0.625
    assert metrics["average_precision"] == pytest.approx(7 / 12)


def test_duplicate_prediction_ids_fail():
    frame = pd.DataFrame({"TransactionID": [1, 1], "isFraud": [0, 1], "score": [0.1, 0.9]})
    with pytest.raises(ValueError, match="transaction ID"):
        summarize_predictions(frame)


def test_cost_threshold_is_selected_without_splitting_ties():
    frame = pd.DataFrame({"TransactionID": [1, 2, 3, 4], "isFraud": [1, 0, 1, 0],
                          "score": [0.9, 0.9, 0.6, 0.2]})
    threshold = choose_cost_threshold(frame, review_cost=1, missed_fraud_cost=4)
    assert threshold == 0.6
    assert decision_counts(frame, threshold) == {
        "true_positive": 2, "false_positive": 1, "false_negative": 0, "true_negative": 1,
    }



def test_no_review_policy_applies_when_later_scores_are_higher():
    frame = pd.DataFrame({"TransactionID": [1, 2], "isFraud": [1, 0], "score": [0.4, 0.3]})
    threshold = choose_cost_threshold(frame, review_cost=2, missed_fraud_cost=1)
    later = frame.assign(score=[0.9, 0.8])
    assert decision_counts(later, threshold)["true_positive"] == 0
