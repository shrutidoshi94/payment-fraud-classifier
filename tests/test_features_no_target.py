"""Guardrails on the feature matrix. Edit FEATURE_FORBIDDEN if you add other leaky columns."""
FEATURE_FORBIDDEN = {"isFraud"}


def check_feature_columns(columns):
    """Call this from your pipeline right before model.fit()."""
    leaked = FEATURE_FORBIDDEN.intersection(columns)
    assert not leaked, f"Target or forbidden columns in features: {leaked}"


def test_target_not_in_features():
    check_feature_columns(["TransactionAmt", "card1"])


def test_detector_catches_target():
    import pytest

    with pytest.raises(AssertionError):
        check_feature_columns(["TransactionAmt", "isFraud"])
