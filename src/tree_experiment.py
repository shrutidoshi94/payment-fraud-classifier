"""Shared feature preparation for chronological boosting experiments."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42
TIME = "TransactionDT"
TARGET = "isFraud"
ID = "TransactionID"


def read_transactions(
    data: Path, basic: bool = False, split: str = "train", nrows: int | None = None,
) -> pd.DataFrame:
    path = data / f"{split}_transaction.csv"
    header = pd.read_csv(path, nrows=0).columns
    features = [ID, TIME, "TransactionAmt", "ProductCD"]
    if TARGET in header:
        features.append(TARGET)
    numeric_attributes = {"card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"}
    types = {
        column: "float32" for column in header
        if column in numeric_attributes or (column.startswith(("V", "C", "D")) and column[1:].isdigit())
    }
    frame = pd.read_csv(
        path, usecols=features if basic else None, dtype=types if not basic else None, nrows=nrows,
    )
    assert frame[ID].is_unique and frame[TIME].notna().all()
    return frame


def identity_join(frame: pd.DataFrame, data: Path, split: str) -> pd.DataFrame:
    extra = pd.read_csv(data / f"{split}_identity.csv").rename(columns=lambda c: c.replace("-", "_"))
    assert extra[ID].is_unique
    extra["has_identity"] = 1
    joined = frame.merge(extra, on=ID, how="left", sort=False, validate="one_to_one")
    assert np.array_equal(frame[ID], joined[ID])
    joined["has_identity"] = joined["has_identity"].fillna(0)
    return joined


def historical_pair(train, valid, keys):
    """Prior count, amount average, and recency for complete keys."""
    inputs = [*keys, TIME, "TransactionAmt"]
    history = train[inputs].dropna(subset=keys)
    daily = (
        history.groupby([*keys, TIME], sort=True, observed=True)["TransactionAmt"]
        .agg(amount="sum", count="size").reset_index()
    )
    histories = daily.groupby(keys, sort=False, observed=True)
    daily["prior_count"] = histories["count"].cumsum() - daily["count"]
    prior_amount = histories["amount"].cumsum() - daily["amount"]
    daily["prior_mean"] = prior_amount / daily["prior_count"].replace(0, np.nan)
    daily["prior_seconds"] = daily[TIME] - histories[TIME].shift()
    columns = ["prior_count", "prior_mean", "prior_seconds"]
    train_summary = train[[*keys, TIME]].merge(
        daily[[*keys, TIME, *columns]], on=[*keys, TIME], how="left",
        validate="many_to_one",
    )
    summary = histories.agg(
        prior_count=("count", "sum"), last_time=(TIME, "max"), amount=("amount", "sum")
    ).reset_index()
    summary["prior_mean"] = summary["amount"] / summary["prior_count"]
    valid_summary = valid[[*keys, TIME]].merge(
        summary, on=keys, how="left", validate="many_to_one",
    )
    valid_summary["prior_seconds"] = valid_summary[TIME] - valid_summary["last_time"]
    assert train_summary["prior_seconds"].dropna().gt(0).all()
    assert valid_summary["prior_seconds"].dropna().gt(0).all()
    return train_summary[columns], valid_summary[columns]


HISTORY_FREQUENCY_COLUMNS = ("card1", "card2", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo")


def fit_history_statistics(train):
    """Capture vocabulary order and frequency tables for consistent inference."""
    return {
        "categories": {
            name: train[name].dropna().unique().tolist()
            for name in train.drop(columns=[ID, TARGET], errors="ignore").select_dtypes(exclude="number")
        },
        "frequencies": {
            name: list(train[name].value_counts(normalize=True).items())
            for name in HISTORY_FREQUENCY_COLUMNS
        },
    }


def prepare_pair(train, valid, feature_set, *, statistics=None):
    assert train.empty or train[TIME].max() < valid[TIME].min()
    assert set(train[ID]).isdisjoint(valid[ID])
    if feature_set == "basic":
        columns = ["TransactionAmt", "ProductCD"]
    else:
        columns = train.columns.drop([ID, TARGET], errors="ignore")
    x_train, x_valid = train[columns].copy(), valid[columns].copy()
    if feature_set in {"history", "uid"}:
        for x in (x_train, x_valid):
            x["elapsed_hour"] = (x[TIME] // 3600) % 24
            x["elapsed_weekday"] = (x[TIME] // 86400) % 7
            for column in ("D1", "D4", "D10", "D15"):
                x[f"{column}_minus_day"] = x[column] - x[TIME] / 86400
        for keys in (
            ["card1"], ["card1", "addr1"], ["card1", "addr1", "P_emaildomain"],
            ["addr1"], ["P_emaildomain"],
        ):
            prior_train, prior_valid = historical_pair(train, valid, keys)
            prefix = "_".join(keys)
            for metric in prior_train:
                x_train[f"{prefix}_{metric}"] = prior_train[metric].to_numpy()
                x_valid[f"{prefix}_{metric}"] = prior_valid[metric].to_numpy()
        if feature_set == "uid":
            uid_columns = ["card1", "addr1", TIME, "D1", "TransactionAmt"]
            histories = []
            for portion in (train, valid):
                proxy = portion[uid_columns].copy()
                proxy["first_seen_day"] = np.floor(proxy[TIME] / 86400 - proxy["D1"])
                histories.append(proxy)
            earlier, later = historical_pair(*histories, ["card1", "addr1", "first_seen_day"])
            for source, history in ((x_train, earlier), (x_valid, later)):
                for metric in history:
                    source[f"uid_{metric}"] = history[metric].to_numpy()
                source["amount_minus_uid_history"] = (
                    source["TransactionAmt"] - source["uid_prior_mean"]
                )
        for column in HISTORY_FREQUENCY_COLUMNS:
            frequencies = (train[column].value_counts(normalize=True) if statistics is None
                           else dict(statistics["frequencies"][column]))
            x_train[f"{column}_frequency"] = train[column].map(frequencies)
            x_valid[f"{column}_frequency"] = valid[column].map(frequencies)
    vocabularies = (statistics["categories"] if statistics is not None else {
        column: x_train[column].dropna().unique()
        for column in x_train.select_dtypes(exclude="number")
    })
    for column, vocabulary in vocabularies.items():
        categories = pd.Index(vocabulary)
        x_train[column] = categories.get_indexer(x_train[column])
        x_valid[column] = categories.get_indexer(x_valid[column])
    assert x_train.columns.equals(x_valid.columns) and TARGET not in x_train
    return x_train.astype("float32"), x_valid.astype("float32")


def model_factory(model_name, feature_set, threads=3, overrides=None):
    small = feature_set == "basic"
    if model_name == "XGBoost":
        from xgboost import XGBClassifier

        settings = {
            "n_estimators": 120 if small else 500, "max_depth": 3 if small else 7,
            "learning_rate": 0.06, "min_child_weight": 6, "subsample": 0.85, "colsample_bytree": 0.8,
            "n_jobs": threads, "random_state": SEED, "tree_method": "hist", "device": "cpu",
        }
        settings.update(overrides or {})
        return XGBClassifier(**settings)
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier

        settings = {
            "n_estimators": 700, "learning_rate": 0.045, "num_leaves": 63, "min_child_samples": 45,
            "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.8, "random_state": SEED,
            "n_jobs": threads, "verbosity": -1, "deterministic": True, "force_col_wise": True,
        }
        settings.update(overrides or {})
        return LGBMClassifier(**settings)
    if model_name == "CatBoost":
        from catboost import CatBoostClassifier

        settings = {
            "iterations": 550, "depth": 7, "learning_rate": 0.075, "thread_count": threads,
            "random_seed": SEED, "verbose": False, "allow_writing_files": False,
        }
        settings.update(overrides or {})
        return CatBoostClassifier(**settings)
    raise ValueError(f"Unknown tree model {model_name!r}")


def score_predictions(labels, scores):
    assert len(labels) == len(scores) and np.isfinite(scores).all()
    assert np.min(scores) >= 0 and np.max(scores) <= 1
    top = np.argsort(-scores, kind="stable")[: max(1, int(np.ceil(len(labels) * 0.01)))]
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "recall_at_1pct": np.asarray(labels)[top].sum() / np.sum(labels),
    }


def run_fold(model_name, feature_set, train, valid, overrides=None, include_learning_curve=False):
    start = perf_counter()
    x_train, x_valid = prepare_pair(train, valid, feature_set)
    model = model_factory(model_name, feature_set, overrides=overrides)
    model.fit(x_train, train[TARGET])
    scores = model.predict_proba(x_valid)[:, 1]
    train_scores = model.predict_proba(x_train)[:, 1]
    metrics = score_predictions(valid[TARGET], scores)
    metrics.update(
        train_auc=roc_auc_score(train[TARGET], train_scores),
        train_ap=average_precision_score(train[TARGET], train_scores),
        fraud_rate=valid[TARGET].mean(), seconds=perf_counter() - start,
    )
    predictions = pd.DataFrame({ID: valid[ID], TARGET: valid[TARGET], "score": scores})
    if include_learning_curve:
        curve = learning_curve(model, model_name, x_train, train[TARGET], x_valid, valid[TARGET])
        return model, x_valid, metrics, predictions, curve
    return model, x_valid, metrics, predictions


def learning_curve(model, name, x_train, y_train, x_valid, y_valid):
    """Rank scores at comparable model sizes for overfit diagnostics."""
    settings = model.get_params()
    size = settings.get("n_estimators") or settings["iterations"]
    rows = []
    for rounds in sorted({max(1, int(size * fraction)) for fraction in (0.25, 0.5, 0.75, 1)}):
        if name == "XGBoost":
            predict_settings = {"iteration_range": (0, rounds)}
        elif name == "LightGBM":
            predict_settings = {"num_iteration": rounds}
        else:
            predict_settings = {"ntree_end": rounds}
        rows.append({
            "trees": rounds,
            "train_roc_auc": roc_auc_score(y_train, model.predict_proba(x_train, **predict_settings)[:, 1]),
            "validation_roc_auc": roc_auc_score(y_valid, model.predict_proba(x_valid, **predict_settings)[:, 1]),
        })
    return pd.DataFrame(rows)
