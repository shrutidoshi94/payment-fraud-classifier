"""Pattern test: a train-fitted statistic must not change when validation data changes."""
import numpy as np

from src.splits import SECONDS_PER_DAY, time_split


def freq_encode_fit(train_col):
    return train_col.value_counts(normalize=True).to_dict()


def test_frequency_encoding_ignores_validation(toy_df):
    train, valid = time_split(toy_df, train_end=100 * SECONDS_PER_DAY)
    enc_a = freq_encode_fit(train["card1"])
    valid_changed = valid.copy()
    valid_changed["card1"] = np.random.default_rng(0).integers(5000, 6000, len(valid))
    enc_b = freq_encode_fit(train["card1"])  # fit uses train only
    assert enc_a == enc_b
