"""Check that payment histories honor fold and timestamp boundaries."""

import pandas as pd

from src.tree_experiment import historical_pair, prepare_pair


def test_history_excludes_same_timestamp_and_validation_payments():
    train = pd.DataFrame({
        "card1": [1, 1, 1],
        "TransactionDT": [10, 10, 20],
        "TransactionAmt": [2.0, 6.0, 12.0],
    })
    valid = pd.DataFrame({
        "card1": [1, 1, 2],
        "TransactionDT": [30, 40, 40],
        "TransactionAmt": [100.0, 600.0, 10.0],
    })
    train_result, valid_result = historical_pair(train, valid, ["card1"])

    assert train_result["prior_count"].tolist() == [0, 0, 2]
    assert train_result.iloc[2]["prior_mean"] == 4.0
    assert train_result.iloc[2]["prior_seconds"] == 10
    assert valid_result["prior_count"].iloc[:2].tolist() == [3, 3]
    assert valid_result["prior_mean"].iloc[:2].tolist() == [20 / 3, 20 / 3]
    assert valid_result["prior_seconds"].iloc[:2].tolist() == [10, 20]
    assert valid_result.iloc[2].isna().all()


def test_tree_categories_are_fit_on_training_only():
    train = pd.DataFrame({
        "TransactionID": [1, 2],
        "TransactionDT": [10, 20],
        "ProductCD": ["W", "C"],
        "TransactionAmt": [2.5, 7.0],
        "isFraud": [0, 1],
    })
    valid = pd.DataFrame({
        "TransactionID": [3, 4],
        "TransactionDT": [30, 40],
        "ProductCD": ["C", "Unknown"],
        "TransactionAmt": [5.0, 8.0],
        "isFraud": [1, 0],
    })
    x_train, x_valid = prepare_pair(train, valid, "basic")
    assert list(x_train) == list(x_valid) == ["TransactionAmt", "ProductCD"]
    assert x_train["ProductCD"].tolist() == [0, 1]
    assert x_valid["ProductCD"].tolist() == [1, -1]
