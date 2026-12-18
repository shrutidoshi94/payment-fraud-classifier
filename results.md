# Payment fraud classifier results

[Evaluation protocol](project.md) · [Progress log](log.md)

## Reference scores

| Reference | Evaluation data | ROC-AUC | Accuracy | Fraud recall | Status |
|---|---|---:|---:|---:|---|
| Predict non-fraud for every payment | All 590,540 labeled payments | — | 96.50% | 0% | Calculated from label counts |
| Supplied XGBoost benchmark | Notebook's local 75/25 split | 0.9472 | — | — | Reported by notebook, reproduction pending |

Success requires unrounded ROC-AUC above **0.9472** on the benchmark holdout.

## Development runs

The first planned run is logistic regression on amount and product code. Add one row per run and fold. Link each run to its independently executable notebook. Add links to saved configuration and predictions when available.

| Run ID | Model and feature set | Fold | Device | Train ROC-AUC | Validation ROC-AUC | Validation average precision | Recall at top 1% | Runtime | Notebook, artifacts, and outcome |
|---|---|---|---|---:|---:|---:|---:|---|---|

## Final holdout

Pending. Record the holdout ID set, frozen challenger, reproduced benchmark, unrounded ROC-AUC difference, average precision, and recall at the 1% review budget. Label any later runs on the same holdout exploratory.

## Kaggle submissions

Pending. Record the run ID, submission ID, date, and leaderboard score when available.
