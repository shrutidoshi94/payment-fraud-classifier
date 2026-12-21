# Past-only ensemble demo

This separate FastAPI app serves the frozen 50/50 LightGBM–XGBoost recipe from notebook 009. It accepts a fictional target payment and up to 250 earlier transactions, with optional raw IEEE-CIS-style feature values. Use elapsed seconds on the same reference clock as the training data. The example endpoint provides a sample after the training cutoff. The browser form offers field help, optional earlier-payment rows, and input limits. The API still accepts JSON for programmatic use.

The API rejects future and same-time history, repeated IDs, and label fields. It computes counts, means, and recency from supplied earlier rows, using training-fitted vocabularies and frequency tables. Requests do not update stored history. Anonymized source features such as V columns cannot be inferred from amount or card fields and are missing unless explicitly supplied. Scores from sparse fictional inputs are demonstration outputs. Notebook 009's holdout score was measured with its research inputs and training history.

## Run locally

From the repository root, with the project requirements and competition CSVs available:

```sh
python -m scripts.export_ensemble
python -m pip install -r deployment/ensemble/requirements.txt
OMP_NUM_THREADS=1 uvicorn deployment.ensemble.app:app --host 127.0.0.1 --port 7860 --no-access-log
```

Open [the form](http://127.0.0.1:7860/) or try the generated sample through the API:

```sh
curl -fsS http://127.0.0.1:7860/example | \
  curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:7860/predict
```

## Render setup

Use a separate Python web service rooted at the repository root. The existing two-input demo can continue serving independently. Keep the CSVs and model files out of the Git repository.

Package the three exported files `manifest.json`, `lightgbm.txt`, and `xgboost.ubj` as a ZIP with those exact root-level names. Host it in approved private artifact storage, and configure a build-accessible HTTPS URL and expected SHA-256 as Render environment variables `FRAUD_ENSEMBLE_BUNDLE_URL` and `FRAUD_ENSEMBLE_BUNDLE_SHA256`. The fetch script verifies the digest before unpacking. Use a URL that remains valid for future builds. For a private Hugging Face model repository, use the revision-pinned `huggingface.co/.../resolve/...` HTTPS URL and store a repository-scoped, read-only token in Render as `FRAUD_ENSEMBLE_HF_TOKEN`. Render secret files share a 1 MB limit. [Render secret file limits](https://render.com/docs/configure-environment-variables#secret-files)

- Build command: `pip install -r deployment/ensemble/requirements.txt && python -m deployment.ensemble.fetch_bundle`
- Start command: `OMP_NUM_THREADS=1 uvicorn deployment.ensemble.app:app --host 0.0.0.0 --port "$PORT" --no-access-log`
- Health check path: `/health`
