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


def test_history_frequencies_use_training_rows_and_drop_labels():
    train = pd.DataFrame({
        "TransactionID": [1, 2, 3],
        "TransactionDT": [10, 20, 30],
        "TransactionAmt": [2.5, 7.0, 8.0],
        "card1": [1, 1, 2],
        "card2": [2, 2, 2],
        "addr1": [3, 3, 3],
        "P_emaildomain": ["example.com"] * 3,
        "R_emaildomain": ["example.com"] * 3,
        "DeviceInfo": ["device"] * 3,
        "D1": [0, 0, 0],
        "D4": [0, 0, 0],
        "D10": [0, 0, 0],
        "D15": [0, 0, 0],
        "isFraud": [0, 1, 0],
    })
    validation = train.iloc[:2].assign(TransactionID=[4, 5], TransactionDT=[40, 50], card1=[2, 9])
    x_train, x_valid = prepare_pair(train, validation, "history")

    assert "isFraud" not in x_train.columns
    assert "isFraud" not in x_valid.columns
    assert x_valid["card1_frequency"].iloc[0] == x_train["card1_frequency"].iloc[2]
    assert abs(x_valid["card1_frequency"].iloc[0] - 1 / 3) < 1e-7
    assert pd.isna(x_valid["card1_frequency"].iloc[1])
