import pytest
from pydantic import ValidationError

from deployment.ensemble.app import Request, matrices
from src.benchmark_features import add_benchmark_keys, benchmark_pair
from src.tree_experiment import fit_history_statistics, prepare_pair

SAMPLE = {"transaction_id": 1, "elapsed_seconds": 200000, "amount": 125, "product_code": "W"}
HISTORY = {
    "transaction_id": 2, "elapsed_seconds": 100000, "amount": 80, "product_code": "W",
    "features": {"card1": 5, "addr1": 10, "D1": 1},
}


@pytest.mark.parametrize("timestamp", [SAMPLE["elapsed_seconds"], SAMPLE["elapsed_seconds"] + 1])
def test_rejects_same_time_and_future_history(timestamp):
    with pytest.raises(ValidationError, match="strictly precede"):
        Request(payment=SAMPLE, earlier_history=[HISTORY | {"elapsed_seconds": timestamp}])


@pytest.mark.parametrize("row", [HISTORY | {"transaction_id": 1},
                               HISTORY | {"features": {"isFraud": 0}}])
def test_rejects_duplicate_ids_and_labels(row):
    with pytest.raises(ValidationError):
        Request(payment=SAMPLE, earlier_history=[row])


def test_serving_features_keep_fitted_vocabulary_and_use_supplied_history():
    from deployment.ensemble.app import frame

    request = Request(payment=SAMPLE | {"features": {"card1": 5, "addr1": 10, "D1": 2}},
                      earlier_history=[HISTORY])
    schema = {"TransactionID": "int64", "TransactionDT": "int64", "TransactionAmt": "float64",
              "ProductCD": "object", "has_identity": "int64", "card1": "float32", "card2": "float32",
              "addr1": "float32", "D1": "float32", "D4": "float32", "D10": "float32", "D15": "float32",
              "P_emaildomain": "object", "R_emaildomain": "object", "DeviceInfo": "object",
              **{c: "float32" for c in ("C1", "C2", "C5", "C6", "C9", "C11", "C13", "C14")}}
    train = frame([Request(payment=HISTORY | {"product_code": "C"}, earlier_history=[]).payment], schema)
    train["isFraud"] = 0
    history = frame(request.earlier_history, schema)
    history["isFraud"] = 0
    target = frame([request.payment], schema)
    _, light = prepare_pair(history, target, "history")
    _, boost = benchmark_pair(history, target)
    manifest = {"schema": schema, "training_cutoff": 150000, "components": {
        "LightGBM": {"features": list(light), "statistics": fit_history_statistics(train)},
        "XGBoost": {"features": list(boost), "statistics": fit_history_statistics(add_benchmark_keys(train))},
    }}
    light, boost = matrices(request, manifest)
    assert light["ProductCD"].iloc[0] == -1  # Only C was known when the models trained.
    assert light["card1_prior_count"].iloc[0] == 1
    assert light["card1_prior_mean"].iloc[0] == 80
    assert boost["approx_customer_prior_count"].iloc[0] == 1
    missing, _ = matrices(Request(payment=request.payment, earlier_history=[]), manifest)
    assert missing["card1_prior_count"].isna().all()
