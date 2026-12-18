import numpy as np
import pandas as pd
import pytest

SECONDS_PER_DAY = 86_400


@pytest.fixture
def toy_df():
    """200 days of synthetic transactions, ~3.5% fraud."""
    rng = np.random.default_rng(42)
    n = 20_000
    return pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": np.sort(rng.integers(0, 200 * SECONDS_PER_DAY, n)),
            "TransactionAmt": rng.gamma(2.0, 50.0, n),
            "card1": rng.integers(1000, 1100, n),
            "isFraud": (rng.random(n) < 0.035).astype(int),
        }
    )
