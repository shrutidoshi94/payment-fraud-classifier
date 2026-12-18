"""Forward-in-time splitting for IEEE-CIS. The only split used for headline results."""
from __future__ import annotations

import pandas as pd

SECONDS_PER_DAY = 86_400
TIME_COL = "TransactionDT"


def time_split(
    df: pd.DataFrame,
    train_end: float,
    gap_days: int = 30,
    valid_end: float | None = None,
    time_col: str = TIME_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train: time <= train_end. Valid: time >= train_end + gap_days (and <= valid_end).
    With no gap, validation starts strictly after train_end.

    Rows inside the gap are dropped, mirroring the delay between training data and scoring in production.
    """
    gap = gap_days * SECONDS_PER_DAY
    train = df[df[time_col] <= train_end]
    valid = df[df[time_col] >= train_end + gap]
    if gap == 0:
        valid = valid[valid[time_col] > train_end]
    if valid_end is not None:
        valid = valid[valid[time_col] <= valid_end]
    assert_no_time_leakage(train, valid, gap_days, time_col)
    return train.copy(), valid.copy()


def assert_no_time_leakage(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    gap_days: int = 30,
    time_col: str = TIME_COL,
) -> None:
    """Raise if validation is not strictly after train end + gap."""
    if len(train) == 0 or len(valid) == 0:
        raise ValueError("Empty train or validation set")
    gap = gap_days * SECONDS_PER_DAY
    train_last = train[time_col].max()
    valid_first = valid[time_col].min()
    if valid_first <= train_last or valid_first < train_last + gap:
        raise AssertionError(
            "Time leakage: validation starts before train end + gap "
            f"(train ends {train_last}, valid starts {valid_first}, gap is {gap})"
        )


def project_splits(df: pd.DataFrame) -> dict[str, tuple[pd.Index, pd.Index]]:
    """Return index labels for two expanding folds and the original benchmark holdout.

    Pass the complete training transactions in CSV row order. The benchmark uses
    the final quarter by position after a left join to unique identity records.
    The development cutoffs are the 50% and 62.5% positions in time order.
    Timestamps at those cutoffs are assigned to the later window.
    """
    if not df.index.is_unique or not df["TransactionID"].is_unique:
        raise ValueError("Row indices and transaction IDs must be unique")
    if df[["TransactionID", TIME_COL]].isna().any().any():
        raise ValueError("Transaction IDs and timestamps must be present")

    benchmark_boundary = 3 * len(df) // 4
    development = df.iloc[:benchmark_boundary]
    holdout = df.iloc[benchmark_boundary:]
    assert_no_time_leakage(development, holdout, gap_days=0)

    ordered = development.sort_values([TIME_COL, "TransactionID"])
    first_cutoff = ordered[TIME_COL].iloc[len(df) // 2]
    second_cutoff = ordered[TIME_COL].iloc[5 * len(df) // 8]
    early = ordered.loc[ordered[TIME_COL] < first_cutoff]
    middle = ordered.loc[ordered[TIME_COL].between(first_cutoff, second_cutoff, inclusive="left")]
    late = ordered.loc[ordered[TIME_COL] >= second_cutoff]
    through_middle = ordered.loc[ordered[TIME_COL] < second_cutoff]
    assert_no_time_leakage(early, middle, gap_days=0)
    assert_no_time_leakage(through_middle, late, gap_days=0)

    return {
        "dev_1": (early.index, middle.index),
        "dev_2": (through_middle.index, late.index),
        "holdout": (ordered.index, holdout.index),
    }
