import numpy as np
import pandas as pd

from src.benchmark_features import _prior_customer_means


def test_customer_means_exclude_matching_timestamps_and_later_rows():
    train = pd.DataFrame({
        "customer": [1, 1, 1, 2],
        "TransactionDT": [10, 10, 15, 20],
        "C1": [2.0, 4.0, 9.0, np.nan],
    })
    valid = pd.DataFrame({"customer": [1, 1, 2], "TransactionDT": [21, 22, 23],
                          "C1": [100, 200, 100]})
    earlier, later = _prior_customer_means(train, valid, ["customer"], ["C1"])
    np.testing.assert_allclose(earlier.ravel(), [np.nan, np.nan, 3, np.nan])
    np.testing.assert_allclose(later.ravel(), [5, 5, np.nan])
