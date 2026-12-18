"""Recompute metrics from saved predictions so reported numbers can be audited.

Usage: python scripts/recompute_metrics.py outputs/preds/xgb_e001.csv
CSV columns required: y_true, y_score
"""
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main(path: str) -> None:
    df = pd.read_csv(path)
    y, s = df["y_true"], df["y_score"]
    print(f"rows={len(df)} fraud_rate={y.mean():.4f}")
    print(f"PR-AUC={average_precision_score(y, s):.4f}")
    print(f"ROC-AUC={roc_auc_score(y, s):.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
