# IEEE-CIS payment fraud classifier

This project explores whether transaction, device, and payment-history signals can rank fraudulent online payments. Of 590,540 labeled payments, 20,663 (3.50%) are labeled fraud. Predicting every payment as legitimate would yield 96.50% accuracy and catch zero fraud.

## Start here

| Document | What you'll find |
|---|---|
| [Exploratory data analysis](notebooks/000_exploratory_data_analysis.ipynb) | Executed checks and charts for transaction volume, fraud prevalence, payment amount, identity coverage, and missingness |
| [Logistic regression baseline](notebooks/001_logistic_regression.ipynb) | Executed baseline with two chronological folds and precision–recall curves |
| [LightGBM history experiment](notebooks/005_lightgbm_history.ipynb) | Executed development comparison with training-only history features |
| [Results](results.md) | Verified scores, evaluation splits, and links to each run |
| [Project plan](project.md) | Model roadmap, leakage rules, and final evaluation protocol |
| [Progress log](log.md) | Completed work and the next open milestone |
| [Interview notes](INTERVIEW_NOTES.md) | Why the project uses time splits, precision–recall metrics, and training-only features |

## Evaluation

Development folds train on earlier transactions and validate on later ones. Feature transformations use fold training data only. The final goal is **ROC-AUC above 0.9472** on the supplied benchmark's holdout. The reference score comes from the benchmark notebook. We also report average precision and recall among the highest-scored 1% of payments, an illustrative review budget.

## Run locally

Use Python 3.12 or 3.13. Download the five CSVs from the [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data) and put them in `ieee-fraud-detection-data/`. Keep the raw dataset and credentials local.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make check
jupyter notebook notebooks/
```

Open a notebook and run it from a clean kernel. Each experiment has its own notebook and declares its inputs and settings. Shared split and pipeline code lives in `src/`, checks in `tests/`, and run utilities in `scripts/`. Generated models and predictions belong in the Git-ignored `artifacts/` directory. See the [local workflow](docs/WORKFLOW.md) for verification and milestone commits.
