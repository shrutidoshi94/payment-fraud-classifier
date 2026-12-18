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

    Rows inside the gap are dropped, mirroring the delay between training data and scoring in production.
    """
    gap = gap_days * SECONDS_PER_DAY
    train = df[df[time_col] <= train_end]
    valid = df[df[time_col] >= train_end + gap]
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
    if valid[time_col].min() < train[time_col].max() + gap:
        raise AssertionError(
            "Time leakage: validation starts before train end + gap "
            f"({valid[time_col].min()} < {train[time_col].max() + gap})"
        )
