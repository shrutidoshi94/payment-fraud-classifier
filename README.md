# Payment fraud detection with forward-in-time validation

I built a model that ranks online payments by fraud risk so a review team can investigate the riskiest ones first. The IEEE-CIS dataset contains **590,540 labeled payments**, with **3.50%** labeled as fraud. I used chronological validation and built history features from earlier training transactions to approximate live scoring.

[Live ensemble demo](https://payment-fraud-ensemble.onrender.com/) · [Ensemble API docs](https://payment-fraud-ensemble.onrender.com/docs) · [Two-input baseline demo](https://payment-fraud-classifier.onrender.com/)

## What the model achieved

| Frozen holdout result | What it means |
|---|---|
| **0.92384 ROC-AUC** | The LightGBM–XGBoost blend improved ranking by **0.00747** over the past-only XGBoost comparator. |
| **0.57773 average precision** | Summarizes precision and recall across thresholds. Fraud prevalence in this holdout was **3.45%**. |
| **25.61% fraud recall at a 1% review budget** | Reviewing the top **1,477** scores would have surfaced **1,306 of 5,100** labeled fraud cases at **88.42% precision**. |

These results come from **147,635 later payments**. The model, feature recipe, and decision policy were frozen before evaluation. [Final evaluation notebook](notebooks/009_frozen_holdout.ipynb)

![Final holdout precision–recall curve and probability calibration plot](docs/figures/holdout-evaluation.png)

The selected probability scale retained the raw scores, so the two calibration curves overlap.

## How I validated it

```mermaid
flowchart LR
    A["Earliest 50%<br/>Train fold 1"] --> B["50% to 62.5%<br/>Validate fold 1"]
    B --> C["62.5% to 75%<br/>Validate fold 2"]
    C --> D["Final 25%<br/>Evaluate frozen blend"]
```

Fold 2 trains on the first two blocks. Encoders and aggregates are fitted inside each training window, and history features exclude transactions at or after the payment being scored.

- **Baseline.** Started with logistic regression on amount and product code, then compared boosted trees on chronological folds.
- **Features.** Tested prior card, address, email, and customer-proxy activity. Feature ablations reversed direction across windows, so I checked improvements across both folds.
- **Model choice.** Averaged LightGBM and past-only XGBoost. Later development-only runs tested specialist routing, calibration, and blend weights.

## Explore the project

| Open | What you'll find |
|---|---|
| [Data exploration](notebooks/000_exploratory_data_analysis.ipynb) | Charts for fraud prevalence, time drift, identity coverage, and missingness |
| [First model](notebooks/001_logistic_regression.ipynb) | A small reproducible baseline and precision–recall curves |
| [Final evaluation](notebooks/009_frozen_holdout.ipynb) | Holdout metrics, review thresholds, calibration, and Tree SHAP |
| [Experiment results](results.md) | Per-fold metrics and links to development notebooks |
| [Evaluation protocol](project.md) and [progress log](log.md) | Split rules, verification checks, and experiment decisions |

Shared model and split code lives in `src/`, tests in `tests/`, and run utilities in `scripts/`. [Contributor workflow](docs/WORKFLOW.md)

## Reproduce locally

Use Python 3.12 or 3.13. Place the five [IEEE-CIS competition CSVs](https://www.kaggle.com/competitions/ieee-fraud-detection/data) in `ieee-fraud-detection-data/`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make check
jupyter notebook notebooks/
```

Run notebook **009** from a clean kernel to generate the holdout predictions and submission file under the Git-ignored `artifacts/009/` directory. Recompute the reported ranking metrics with:

```sh
python scripts/recompute_metrics.py artifacts/009/holdout_predictions.csv
```

## Try the live scoring demos

### History-aware ensemble

[Open the ensemble form](https://payment-fraud-ensemble.onrender.com/) · [Ensemble API docs](https://payment-fraud-ensemble.onrender.com/docs)

1. Select **Load sample** or enter a fictional transaction ID, elapsed time, amount, and product code. Select **ⓘ** beside any field for its meaning and accepted format.
2. Use **Add earlier payment** to enter optional history. Leave unknown card, billing region, and day offset codes blank. Every row needs a unique ID, and each history timestamp must precede the payment you want to score.
3. Select **Score payment**. The built-in example returns **29.17%** with its earlier payment and **27.53%** if you remove that history row.

The form checks numeric formats, digit counts, amount ranges, product codes, and timestamp order. Programmatic clients can still use the JSON API. [Local ensemble setup](deployment/ensemble/README.md)

### Two-input baseline

The [baseline demo](https://payment-fraud-classifier.onrender.com/) uses the amount-and-product logistic regression baseline from notebook 001. The evaluated ensemble requires transaction, identity, and history features. Use fictional payment details. The first request may take longer after the service has been idle.

#### Call the baseline API

Send up to 100 samples to `POST /predict`.

```sh
curl -X POST https://payment-fraud-classifier.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -d '{"payments":[{"amount":125,"product_code":"W"}]}'
```

Verified response for this sample, rounded to six decimals:

```json
{
  "model": "ieee-cis-logistic-baseline-v1",
  "predictions": [{"fraud_score": 0.019776}]
}
```

#### Run the baseline locally

From the environment set up above:

```sh
python -m pip install -r deployment/space/requirements.txt
python -m scripts.export_demo_model
python -m uvicorn deployment.space.app:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860/` for the form or `/docs` for the API. [Demo source and configuration](deployment/space/README.md)

The live service uses Render Free with `deployment/space/` as its root. The fitted model is supplied at runtime, outside Git. [Render web services](https://render.com/docs/web-services)
