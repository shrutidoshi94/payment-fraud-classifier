"""Refit the frozen notebook 009 ensemble on its earlier data and export trusted model files."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark_features import (
    BENCHMARK_V_COLUMNS,
    add_benchmark_keys,
    benchmark_pair,
)
from src.splits import project_splits
from src.tree_experiment import (
    fit_history_statistics,
    identity_join,
    model_factory,
    prepare_pair,
    read_transactions,
)


def export(data: Path, output: Path) -> None:
    metadata = pd.read_csv(data / "train_transaction.csv", usecols=["TransactionID", "TransactionDT"])
    train_ids, holdout_ids = project_splits(metadata)["holdout"]
    raw = identity_join(read_transactions(data, nrows=len(train_ids)), data, "train").loc[train_ids]
    assert set(raw.TransactionID).isdisjoint(metadata.loc[holdout_ids, "TransactionID"])
    cutoff = int(raw.TransactionDT.max())
    # The synthetic row exercises the actual serving schema without reading holdout features.
    sample = pd.DataFrame({column: pd.Series([np.nan], dtype="float64" if pd.api.types.is_numeric_dtype(raw[column]) else "string")
                           for column in raw.columns})
    sample["TransactionID"] = -1
    sample["TransactionDT"] = cutoff + 1
    sample["TransactionAmt"] = 125.0
    sample["ProductCD"] = "W"
    sample["has_identity"] = 0
    sample = sample.drop(columns="isFraud")
    schema = {
        c: str(raw[c].dtype) if pd.api.types.is_numeric_dtype(raw[c]) else "object"
        for c in raw.columns.drop("isFraud")
    }
    output.mkdir(parents=True, exist_ok=True)
    configs = {}
    for name, settings, filename in (
        ("LightGBM", {"n_estimators": 700, "num_leaves": 63, "learning_rate": .045}, "lightgbm.txt"),
        ("XGBoost", {"n_estimators": 300, "max_depth": 7, "max_bin": 128}, "xgboost.ubj"),
    ):
        if name == "XGBoost":
            columns = [c for c in raw if not (c.startswith("V") and c[1:].isdigit())
                       or int(c[1:]) in BENCHMARK_V_COLUMNS]
            fit, later = raw[columns], sample.drop(columns=sample.columns.difference(columns))
            prepare = benchmark_pair
            stats = fit_history_statistics(add_benchmark_keys(fit))
        else:
            fit, later = raw, sample
            def prepare(a, b, **kwargs):
                return prepare_pair(a, b, "history", **kwargs)
            stats = fit_history_statistics(fit)
        print(f"Fitting {name} from {len(fit):,} earlier rows", flush=True)
        x_train, expected = prepare(fit, later)
        # Short supplied history keeps historical state separate from the frozen vocabularies.
        _, actual = prepare(fit.tail(32), later, statistics=stats)
        _, reference = prepare(fit, later, statistics=stats)
        pd.testing.assert_frame_equal(expected, reference)
        assert actual.columns.equals(expected.columns) and "isFraud" not in actual
        model = model_factory(name, "history", overrides=settings)
        model.fit(x_train, fit.isFraud)
        if name == "XGBoost":
            model.save_model(output / filename)
        else:
            model.booster_.save_model(str(output / filename))
        configs[name] = {"features": expected.columns.tolist(), "statistics": stats}
        del x_train, expected, actual, reference, model, fit, later
        gc.collect()
    manifest = {"model": "ieee-cis-frozen-blend-v1", "training_cutoff": cutoff, "seed": 42,
                "schema": schema, "components": configs}
    (output / "manifest.json").write_text(json.dumps(manifest, allow_nan=False))
    print(f"Export complete in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("ieee-fraud-detection-data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ensemble_serving"))
    args = parser.parse_args()
    export(args.data, args.output)
