"""Benchmark-inspired features with a training-only transaction history."""

import numpy as np
import pandas as pd

from src.tree_experiment import TIME, historical_pair, prepare_pair

# The V-column subset follows the supplied notebook's published feature list.
BENCHMARK_V_COLUMNS = {
    1, 3, 4, 6, 8, 11, 13, 14, 17, 20, 23, 26, 27, 30, 36,
    37, 40, 41, 44, 47, 48, 54, 56, 59, 62, 65, 67, 68, 70, 76,
    78, 80, 82, 86, 88, 89, 91, 107, 108, 111, 115, 117, 120, 121, 123,
    124, 127, 129, 130, 136, 138, 139, 142, 147, 156, 162, 165, 160, 166, 178,
    176, 173, 182, 187, 203, 205, 207, 215, 169, 171, 175, 180, 185, 188, 198,
    210, 209, 218, 223, 224, 226, 228, 229, 235, 240, 258, 257, 253, 252, 260,
    261, 264, 266, 267, 274, 277, 220, 221, 234, 238, 250, 271, 294, 284, 285,
    286, 291, 297, 303, 305, 307, 309, 310, 320, 281, 283, 289, 296, 301, 314,
}


def read_benchmark_transactions(data, split="train", nrows=None):
    """Load only the anonymized V features used by the supplied notebook."""
    path = data / f"{split}_transaction.csv"
    header = pd.read_csv(path, nrows=0).columns
    selected = [column for column in header
                if not column.startswith("V") or int(column[1:]) in BENCHMARK_V_COLUMNS]
    dtypes = {name: "float32" for name in selected
              if name[0] in "VCD" and name[1:].isdigit()}
    frame = pd.read_csv(path, usecols=selected, dtype=dtypes, nrows=nrows)
    assert frame.TransactionID.is_unique and frame[TIME].notna().all()
    return frame


def add_benchmark_keys(frame):
    """Approximate customer linkage from card, address, and the D1 time offset."""
    frame = frame.copy()
    day = frame[TIME] / 86_400
    frame["origin_day"] = np.floor(day - frame["D1"])
    frame["amount_cents"] = frame["TransactionAmt"] % 1
    frame["d15_disagrees"] = (frame["D1"] - frame["D15"]).abs() > 3
    return frame


def _prior_customer_means(train, valid, keys, columns):
    """Compute numeric summaries for earlier rows with the same approximate customer."""
    history = train[[*keys, TIME, *columns]].dropna(subset=keys)
    timestamp_groups = history.groupby([*keys, TIME], sort=True, observed=True)
    totals = timestamp_groups[columns].sum()
    counts = timestamp_groups[columns].count()
    levels = list(range(len(keys)))
    prior_totals = totals.groupby(level=levels, sort=False).cumsum() - totals
    prior_counts = counts.groupby(level=levels, sort=False).cumsum() - counts
    earlier = prior_totals / prior_counts.where(prior_counts.ne(0))
    totals_by_customer = totals.groupby(level=levels, sort=False).sum()
    counts_by_customer = counts.groupby(level=levels, sort=False).sum()
    later = totals_by_customer / counts_by_customer.where(counts_by_customer.ne(0))
    earlier = earlier.reindex(pd.MultiIndex.from_frame(train[[*keys, TIME]]))
    valid_keys = pd.Index(valid[keys[0]]) if len(keys) == 1 else pd.MultiIndex.from_frame(valid[keys])
    later = later.reindex(valid_keys)
    return earlier.to_numpy(dtype="float32"), later.to_numpy(dtype="float32")


def benchmark_pair(train, valid, *, statistics=None):
    train, valid = map(add_benchmark_keys, (train, valid))
    x_train, x_valid = prepare_pair(train, valid, "history", statistics=statistics)
    keys = ["card1", "addr1", "origin_day"]
    prior_train, prior_valid = historical_pair(train, valid, keys)
    for metric in prior_train:
        x_train[f"approx_customer_{metric}"] = prior_train[metric].to_numpy(dtype="float32")
        x_valid[f"approx_customer_{metric}"] = prior_valid[metric].to_numpy(dtype="float32")
    summaries = ["C1", "C2", "C5", "C6", "C9", "C11", "C13", "C14", "D4", "D10", "D15"]
    first, second = _prior_customer_means(train, valid, keys, summaries)
    for index, metric in enumerate(summaries):
        x_train[f"approx_customer_prior_{metric}_mean"] = first[:, index]
        x_valid[f"approx_customer_prior_{metric}_mean"] = second[:, index]
    for features in (x_train, x_valid):
        features["amount_minus_customer_history"] = (
            features["TransactionAmt"] - features["approx_customer_prior_mean"]
        )
    # Use time for historical joins and relative features. Exclude its absolute value.
    excluded = ["TransactionDT", "D6", "D7", "D8", "D9", "D12", "D13", "D14", "C3", "M5",
                "id_08", "id_33", "card4", "id_07", "id_14", "id_21", "id_30", "id_32",
                "id_34", *[f"id_{idx}" for idx in range(22, 28)]]
    return x_train.drop(columns=excluded, errors="ignore"), x_valid.drop(columns=excluded, errors="ignore")
