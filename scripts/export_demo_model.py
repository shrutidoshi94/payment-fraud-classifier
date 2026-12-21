"""Refit notebook 001's baseline before the final quarter and export its coefficients."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from deployment.space.app import score_payment
from src.splits import project_splits

FEATURES = ["TransactionAmt", "ProductCD"]
SEED = 42


def export(source: Path, output: Path) -> None:
    metadata = pd.read_csv(source, usecols=["TransactionID", "TransactionDT"])
    train_ids, holdout_ids = project_splits(metadata)["holdout"]
    assert metadata.loc[train_ids, "TransactionDT"].max() < metadata.loc[holdout_ids, "TransactionDT"].min()
    assert train_ids.intersection(holdout_ids).empty
    training = pd.read_csv(source, usecols=["TransactionID", "isFraud", *FEATURES], nrows=len(train_ids))
    assert set(training.TransactionID) == set(metadata.loc[train_ids, "TransactionID"])
    assert set(training.isFraud) == {0, 1}
    transform = ColumnTransformer([
        ("amount", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["TransactionAmt"]),
        ("product", OneHotEncoder(handle_unknown="ignore"), ["ProductCD"]),
    ])
    model = make_pipeline(transform, LogisticRegression(max_iter=1000, random_state=SEED))
    model.fit(training[FEATURES], training.isFraud)
    scaler = transform.named_transformers_["amount"].named_steps["standardscaler"]
    categories = transform.named_transformers_["product"].categories_[0]
    coefficients = model.named_steps["logisticregression"].coef_[0]
    assert set(categories) == {"C", "H", "R", "S", "W"} and scaler.scale_[0] > 0
    artifact = {
        "model": "ieee-cis-logistic-baseline-v1",
        "seed": SEED,
        "intercept": model.named_steps["logisticregression"].intercept_[0],
        "amount_mean": scaler.mean_[0],
        "amount_scale": scaler.scale_[0],
        "amount_weight": coefficients[0],
        "product_weights": dict(zip(categories, coefficients[1:], strict=True)),
    }
    samples = pd.DataFrame([(amount, code) for amount in (1, 50, 250, 1000) for code in categories],
                           columns=FEATURES)
    expected = model.predict_proba(samples)[:, 1]
    actual = [score_payment(artifact, amount, code) for amount, code in samples.itertuples(index=False)]
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    print(f"Exported {artifact['model']} from {len(training):,} earlier rows. Verified 20 synthetic scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("ieee-fraud-detection-data/train_transaction.csv"))
    parser.add_argument("--output", type=Path, default=Path("deployment/space/model.json"))
    args = parser.parse_args()
    export(args.source, args.output)
