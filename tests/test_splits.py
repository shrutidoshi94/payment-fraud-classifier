import pytest

from src.splits import (
    SECONDS_PER_DAY,
    assert_no_time_leakage,
    project_splits,
    time_split,
)


def test_valid_starts_after_train_end_plus_gap(toy_df):
    train_end = 100 * SECONDS_PER_DAY
    train, valid = time_split(toy_df, train_end=train_end, gap_days=30)
    assert train["TransactionDT"].max() <= train_end
    assert valid["TransactionDT"].min() >= train_end + 30 * SECONDS_PER_DAY


def test_no_shared_transaction_ids(toy_df):
    train, valid = time_split(toy_df, train_end=100 * SECONDS_PER_DAY)
    assert set(train["TransactionID"]).isdisjoint(set(valid["TransactionID"]))


def test_gap_rows_are_dropped(toy_df):
    train_end = 100 * SECONDS_PER_DAY
    train, valid = time_split(toy_df, train_end=train_end, gap_days=30)
    in_gap = toy_df[
        (toy_df["TransactionDT"] > train_end)
        & (toy_df["TransactionDT"] < train_end + 30 * SECONDS_PER_DAY)
    ]
    assert len(in_gap) > 0
    assert len(train) + len(valid) == len(toy_df) - len(in_gap)


def test_leakage_detector_catches_overlap(toy_df):
    early = toy_df[toy_df["TransactionDT"] <= 100 * SECONDS_PER_DAY]
    overlapping = toy_df[toy_df["TransactionDT"] >= 90 * SECONDS_PER_DAY]
    with pytest.raises(AssertionError):
        assert_no_time_leakage(early, overlapping, gap_days=30)


def test_fraud_present_in_both_sets(toy_df):
    train, valid = time_split(toy_df, train_end=100 * SECONDS_PER_DAY)
    assert train["isFraud"].sum() > 0 and valid["isFraud"].sum() > 0


def test_project_splits_match_benchmark_and_expand(toy_df):
    splits = project_splits(toy_df)
    development, holdout = splits["holdout"]
    assert holdout.equals(toy_df.index[3 * len(toy_df) // 4:])
    first_train, first_valid = splits["dev_1"]
    second_train, second_valid = splits["dev_2"]
    assert first_train.union(first_valid).equals(second_train)
    assert second_train.union(second_valid).equals(development)
    for train, valid in splits.values():
        assert train.intersection(valid).empty
        assert toy_df.loc[train, "TransactionDT"].max() < toy_df.loc[valid, "TransactionDT"].min()



def test_equal_timestamp_is_not_forward_in_time(toy_df):
    same_timestamp = toy_df.iloc[[0]]
    with pytest.raises(AssertionError):
        assert_no_time_leakage(same_timestamp, same_timestamp, gap_days=0)
