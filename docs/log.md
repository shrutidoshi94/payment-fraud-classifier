# Payment fraud classifier progress log

[Project plan](project.md) · [Run results](results.md)

## Current status

The frozen LightGBM–XGBoost blend scored 0.92384 ROC-AUC and 0.57773 average precision. The ensemble is live. Use development folds for follow-up experiments and reserve a fresh period for any new final claim.

## December 18, 2026

### Completed

- Inspected the five competition CSV schemas and identified `TransactionID` as the join key. The train and test identity files use underscores and hyphens, respectively, in their anonymized column names.
- Counted 590,540 labeled payments in the training data. Of these, 20,663 are labeled fraud (3.50%) and 569,877 are labeled non-fraud. Predicting non-fraud for every payment gives 96.50% accuracy and zero fraud recall.
- Planned chronological development folds, checks for leakage and model fit, and the model sequence from logistic regression through XGBoost, LightGBM, CatBoost, prediction averaging, and stacking.
- Selected local CPU for initial training. Kaggle GPU is the first option when tree fitting warrants acceleration. Modal is an option for repeatable remote runs.

- Installed Kaggle CLI 2.2.5 with uv and verified that `uv tool run --offline kaggle competitions files ieee-fraud-detection` lists all five competition files.

- Executed [the standalone EDA notebook](../notebooks/000_exploratory_data_analysis.ipynb) from a fresh kernel with Jupyter nbconvert. Dataset checks passed and the notebook saved three charts with written findings.

- Verified the exact benchmark final-quarter split (442,905 training rows and 147,635 holdout rows) and both chronological development folds.
- Executed the [logistic regression baseline](../notebooks/001_logistic_regression.ipynb) from a clean kernel. Validation ROC-AUC was 0.7252 and 0.7643 across the two folds.

- Executed two-feature XGBoost and the 700-tree LightGBM history run on both chronological folds. LightGBM reached 0.9061 and 0.9319 ROC-AUC, with a fit gap above the review threshold on both.

- Ran [a chronological stacking experiment](../notebooks/010_basic_stacking.ipynb) on the two-feature models. The stack did not beat XGBoost on the first fold and was effectively tied with averaging on the second.

- Executed the lean [CatBoost history run](../notebooks/006_catboost_history.ipynb). It scored 0.8654 and 0.8975 ROC-AUC on the two folds.

- Executed [XGBoost with transaction and history features](../notebooks/004_xgboost_history.ipynb). Its development ROC-AUC was 0.8888 and 0.9160, below LightGBM on both folds.

- Completed a [two-configuration LightGBM Optuna screen](../notebooks/008_lightgbm_uid_optuna.ipynb) with a customer proxy. Its best lean recipe improved the train–validation gaps and lost ROC-AUC against the larger LightGBM on both folds.

- Ran the lean [raw-feature XGBoost experiment](../notebooks/003_xgboost_raw.ipynb). It scored 0.8778 and 0.9066 ROC-AUC. The raw and history runs used different tree settings, so this does not isolate the effect of feature engineering.

- Verified the [past-only benchmark-inspired XGBoost](../notebooks/007_benchmark_history.ipynb) on both folds. The equal-weight average of this run and LightGBM improved development ROC-AUC on both folds, so the blend was frozen for evaluation.

- Evaluated the frozen blend once on 147,635 benchmark holdout payments. It scored 0.923843682012743 ROC-AUC versus 0.916371239399748 for the past-only comparator.

- Reran the holdout notebook in a clean kernel with Jupyter nbconvert. Recomputed ROC-AUC and average precision from its saved predictions with `python scripts/recompute_metrics.py artifacts/009/holdout_predictions.csv`. Verified the submission has 506,691 rows, aligned IDs, and finite probabilities.

- Completed two-configuration Optuna screens for XGBoost and CatBoost using only the development folds. Both finished below the frozen blend on both folds.

## Development-only feature ablation

- Ran [notebook 013](../notebooks/013_feature_ablation.ipynb) from a clean kernel and verified all ten fold/variant outputs. Every ablated block changed ROC-AUC in opposite directions across folds. The final holdout labels were excluded from this experiment.

## Development-only drift and recency check

- Executed [notebook 014](../notebooks/014_recency_and_drift.ipynb) from a fresh kernel. Verified the policies used identical validation IDs and labels. The 60-day training window lowered ROC-AUC in both periods. A 30-day weight half-life helped only the later period.

## Development-only customer-history routing

- Ran [notebook 015](../notebooks/015_customer_history_routing.ipynb) in a clean kernel. Verified that its shared control exactly reproduced run 014 and that both policies scored identical validation IDs. The seen specialist improved its own cohort, while the combined ranking declined on both folds.

## Development-only hybrid routing and calibration

- Executed [notebook 016](../notebooks/016_calibrated_history_hybrid.ipynb) from a clean kernel. Verified validation IDs, shared scores, and raw hybrid scores against run 015. The calibrated hybrid beat the shared LightGBM on both folds while the frozen blend retained the highest ROC-AUC.

## Development-only blend component swap

- Executed [notebook 017](../notebooks/017_blend_component_swap.ipynb) in a fresh kernel using verified saved development predictions. Reproduced the original blend ROC-AUC on both folds. Replacing LightGBM with the calibrated hybrid lowered ROC-AUC and average precision on both folds.

## Development-only matched-capacity hybrid blend

- Ran [notebook 018](../notebooks/018_matched_capacity_hybrid_blend.ipynb) in a clean kernel, training the 700-tree specialist and earlier calibration models. Verified both folds reproduce the original blend and use identical transaction IDs, labels, and XGBoost scores. The calibrated replacement improved average precision on both folds with mixed ROC-AUC changes.

## Development-only three-component blend

- Executed [notebook 019](../notebooks/019_tuned_three_component_blend.ipynb) from a clean kernel. Fitted the component recipes on earlier data and selected one weight vector before both development validation periods. Independently verified the saved blend formulas and exact comparison IDs. Average precision improved on both development folds and ROC-AUC fell slightly on both.

## Development-only fine blend grid

- Executed [notebook 020](../notebooks/020_fine_blend_weight_grid.ipynb) in a clean kernel. Selected 40/40/20 using the earlier window and verified the exact scores and matching transaction IDs on both development folds. ROC-AUC and average precision improved in both periods.

## Development-only expanded blend grid

- Executed [notebook 021](../notebooks/021_expanded_blend_weight_grid.ipynb) in a fresh kernel. The earlier-data grid selected 35/35/30. Verified the frozen formula and exact transaction alignment. Average precision improved relative to 40/40/20 while ROC-AUC declined slightly on both folds.

## Development-only fine blend grid with a ROC-AUC floor

- Executed [notebook 022](../notebooks/022_auc_floor_blend_grid.ipynb) in a fresh kernel. The earlier tuning window selected 34.75/35.25/30 under the 40/40/20 ROC-AUC floor. Verified the saved formulas and matching IDs. The selection improved average precision but lost a small amount of ROC-AUC on both development folds.

## Forward-in-time repository cleanup

- Removed the batch evaluation notebooks, reproduction code, and score references. Preserved the verified chronological experiments and their metrics. Recomputed the frozen holdout metrics from saved predictions and passed all 18 tests. Moved the original notebook and batch outputs to a local archive outside the checkout. Future comparisons use the same forward-in-time rules and independent data for a new final evaluation.

## Portfolio organization

- Reworked the README around the frozen holdout result, the review-budget example, and a visual split diagram. Reused the final notebook's precision–recall and calibration chart. Verified the review counts against saved predictions and checked the documentation links. Moved contributor role guides under `docs/agents/` and updated the interview notes before moving them outside the checkout.
- Keep the README linked to verified results. Any new final comparison needs an independent evaluation period.

## FastAPI portfolio demo

- Added a Docker Space package with a sample-payment form and a batch scoring API. Exported the notebook 001 logistic model recipe using the first 442,905 payments. The exporter read final-quarter IDs and timestamps for split checks only. Its scorer matched scikit-learn on 20 synthetic samples.
- Verified the form, API documentation, health endpoint, and a real model request over local HTTP. Ruff and 25 tests passed. The Docker daemon was unavailable locally. Hugging Face CLI confirmed that it is signed out, so publishing the Space is pending account sign-in.

## Render Free deployment

- Deployed the existing FastAPI baseline at [payment-fraud-classifier.onrender.com](https://payment-fraud-classifier.onrender.com/) as a Python web service with the Free compute plan. Render installs dependencies from `deployment/space/requirements.txt`, starts Uvicorn on `$PORT`, and checks `/health`. The exported coefficients are supplied as a runtime file outside Git.
- Verified the public form, API docs, and health check over HTTP. The hosted `POST /predict` returned `0.01977627070317063` for the fictional amount `125` and product code `W`, matching the local result. Linked the demo from the README.
- Moved the live demo and API documentation links near the top of the README and added a hosted API example. Retested the example over HTTPS and verified the documented response. For future demo changes, verify the public endpoint before updating the example.

## History-aware ensemble serving

- Refit the notebook 009 recipe on the chronological training prefix and exported the exact feature schema, training-only vocabularies and frequencies, and native tree model files. Checked that frozen statistics reproduce the original feature transformation. No final-quarter features or labels were used in export.
- Verified the local ensemble form and score endpoint with the exported files. The fictional example scored 0.291664 with one earlier payment and 0.275322 without history. Future history returned HTTP 422. The full test suite with API tests passed.
- The private ZIP is 2,831,478 bytes, above the Render secret-file limit. The separate ensemble service is ready for deployment once private, build-accessible artifact storage is configured. The public baseline stays available during setup.

## Private ensemble artifact storage

- Uploaded the ensemble ZIP to the approved private Hugging Face model repository. Verified repository visibility, pinned the uploaded revision, and rebuilt the three files locally through the authenticated Render fetcher. All files matched the original bytes and all 30 tests passed.
- Configure Render with a repository-scoped read token before publishing the ensemble endpoint. Keep the existing baseline service separate.

## Live ensemble deployment

- Deployed the separate [ensemble demo](https://payment-fraud-ensemble.onrender.com/) on Render Free. The build authenticated to the private model repository and verified the bundle SHA-256 before installation. The baseline remains separately available.
- Verified the public form, health endpoint and sample prediction. The sample scored 0.2916640329550547 with one earlier payment and 0.275322003950677 without history. A future-history request returned HTTP 422. Linked the verified demo and API documentation in the README.

## Ensemble form inputs

- Replaced the browser JSON editor with labeled payment fields, per-field help, and removable prior-payment rows. Added character, length, range, duplicate-ID, and earlier-timestamp checks while preserving the JSON API. Checked JavaScript syntax and ran all 30 tests. Verified the deployed form showed field help, accepted decimal amounts, rejected letters in numeric fields and same-time history, and supported adding and removing rows. The live sample returned a 29.17% score. Keep future form changes aligned with the API schema.

- Updated the README with the live ensemble form walkthrough, the verified sample scores, and the field and history rules. Kept the baseline API example in its own section. Keep both demo links and examples aligned with their deployed interfaces.

## Baseline demo retirement

- Suspended the two-input logistic regression service on Render and removed its hosted links and API example from the README. Render confirmed the suspension. The baseline notebook remains available for reproducing the model comparison.
- Checked that the baseline Hugging Face Space was absent and that the live ensemble health endpoint returned `ieee-cis-frozen-blend-v1`. The ensemble remains the public demo. Verify the ensemble form and API before documenting future deployment changes.

## Repository organization

- Moved the evaluation protocol, progress log, and experiment results into `docs/`. Updated the README, contributor instructions, and notebook links to use the new paths.
- Checked the local links in the affected documentation. Start with the [README](../README.md) for the demo and reproduction steps, and use this folder for future experiment records.

- Removed the redundant Claude Code instructions and updated the contributor workflow. Verified that the workflow points to `AGENTS.md` and that no active documentation references the removed file. Use `AGENTS.md` for future sessions.

## Repository review

- Removed the separate agent workflow and role prompts. Updated stale setup and deployment text and corrected copied explanations in notebooks 002 and 003. `AGENTS.md` is the contributor guide.
- Replaced template tests with checks against the feature pipeline and evaluation code. Ruff, 15 project tests, 12 deployment tests, and 77 local documentation links passed. The notebook edits changed only Markdown, so no models were retrained. Use `make check` for future project checks.

## Retired baseline deployment files

- Removed the retired logistic regression app, its model exporter, and its deployment tests. Kept [notebook 001](../notebooks/001_logistic_regression.ipynb) and its comparison results.
- Moved the FastAPI and Uvicorn requirements into the ensemble's own dependency file so its Render build can run independently. Verified with `make check` and `pytest -q deployment` after installing from the ensemble requirements. Ruff and all 20 tests passed. Use the [ensemble deployment guide](../deployment/ensemble/README.md) for future serving changes.
