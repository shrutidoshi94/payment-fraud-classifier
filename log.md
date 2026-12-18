# Payment fraud classifier progress log

[Project plan](project.md) · [Run results](results.md)

## Current status

The project is preparing its first baseline and setting up chronological splits. The label counts are recorded below. The first planned model is logistic regression on payment amount and product code, run locally on CPU.

## December 18, 2026

### Completed

- Inspected the five competition CSV schemas and identified `TransactionID` as the join key. The train and test identity files use underscores and hyphens, respectively, in their anonymized column names.
- Counted 590,540 labeled payments in the training data. Of these, 20,663 are labeled fraud (3.50%) and 569,877 are labeled non-fraud. Predicting non-fraud for every payment gives 96.50% accuracy and zero fraud recall.
- Reviewed the supplied XGBoost notebook and set the success criterion to ROC-AUC strictly greater than **0.9472** on the benchmark holdout. The score is reported by the supplied notebook and reproduction is pending.
- Planned chronological development folds, checks for leakage and model fit, and the model sequence from logistic regression through XGBoost, LightGBM, CatBoost, prediction averaging, and stacking.
- Selected local CPU for initial training. Kaggle GPU is the first option when tree fitting warrants acceleration. Modal is an option for repeatable remote runs.

- Installed Kaggle CLI 2.2.5 with uv and verified that `uv tool run --offline kaggle competitions files ieee-fraud-detection` lists all five competition files.

- Executed [the standalone EDA notebook](notebooks/000_exploratory_data_analysis.ipynb) from a fresh kernel with Jupyter nbconvert. Dataset checks passed and the notebook saved three charts with written findings.

### Next up

- Save the benchmark holdout transaction IDs and chronological development folds. Verify the transaction IDs and time boundaries before fitting.
- Train logistic regression on amount and product code. Record training and validation ROC-AUC and average precision for the first fold, then repeat on the second fold.

## Training runs

The first run is pending. Record per-fold metrics and artifacts in [results.md](results.md).

Update this log after each work session. Use [project.md](project.md) for the evaluation protocol and milestone criteria.
