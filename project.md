# IEEE-CIS payment fraud classifier

## Goal

Learn to build and evaluate a fraud classifier from scratch, then try to beat the supplied XGBoost benchmark on the same held-out transactions. The [benchmark notebook](xgb-fraud-with-magic-0-9600%28Benchmark%20Solution%29.ipynb) reports a leaderboard ROC-AUC of **0.9600**. That score comes from Kaggle's test data. **Success requires a final holdout ROC-AUC strictly greater than 0.9472.** This is the local score reported by the supplied benchmark on its 75/25 split. Verify that our comparison uses the same held-out transaction IDs, and report the reproduced benchmark score and the difference alongside our score. Record any Kaggle score separately and compare leaderboard scores only if they refer to the same split and submission recipe. [Competition evaluation](https://www.kaggle.com/competitions/ieee-fraud-detection/overview/evaluation)

Of the 590,540 labeled payments, 20,663 are marked as fraud (3.50%). Predicting non-fraud for every payment would give 96.50% accuracy and catch zero frauds. Use **ROC-AUC** to compare with the benchmark. It measures how well the model ranks fraudulent payments above legitimate ones. Also report **average precision** and **recall among the highest-scored 1% of payments**. The latter answers an operational question using an illustrative review budget: what share of known fraud would we catch if we reviewed 1 in 100 payments?

## Project instructions

- Never evaluate on a random split. All validation, including inner folds for stacking and early stopping, is forward-in-time.
- Fit encoders, scalers, and aggregations on training data only. Within each fold, compute training-row history using strictly earlier training transactions. Build validation features from eligible training history only and keep validation rows out of aggregate updates.
- Set and log a random seed in every experiment, including the baseline and each model or ensemble comparison.
- Explain each change in plain language. Record what changed, why it might help, and what the results showed so you can defend the decision in an interview. Capture key decisions in [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md).

## Local work and GitHub

Work in the local payment-fraud-classifier checkout. Commit and push coherent changes to GitHub after each verified milestone or experiment. Stage only project files intended for Git. Keep raw competition data, credentials, virtual environments, and generated model artifacts local.

## Verification and session review

- Add a test or executable sanity check for every pipeline step. Check the input schema and unique transaction IDs when loading, row counts and keys when joining, and disjoint IDs plus `max(train.TransactionDT) < min(validation.TransactionDT)` for each split. Check training-only feature fitting and history cutoffs, score alignment and finiteness, and submission IDs and order. Stop and fix failed checks before recording the run as verified.
- After each session, rerun the changed code from a clean notebook kernel or a fresh script process. Use the saved configuration and seed. Compare the resulting split, row counts, and metrics with the recorded result. Record the command or notebook, what was checked, and any differences in [log.md](log.md). Mark externally reported scores as such until reproduced.
- Personally rerun the code that produced any result you plan to present. Use the saved instructions to reproduce it and check the output against [results.md](results.md).
- At the end of each session, explain the change aloud without looking at the code. Cover what changed, why you chose it, how you verified it, and what the results showed. If you get stuck, ask for a walkthrough and try the explanation again. Capture the explanation in [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md).

## Portfolio milestones

- [x] Inspect CSV schemas and count the training labels.
- [x] **Baseline.** Verify and save the chronological splits, then fit logistic regression on amount and product code. Log ROC-AUC, average precision (the precision–recall summary used here), and fold prevalence. Fit a simple XGBoost model on the same inputs for comparison.
- [x] **EDA writeup.** Document missingness, identity join coverage, and how transaction volume, fraud prevalence, and feature distributions change across weeks. Include payment and fraud counts alongside rates.
- [x] **Feature engineering.** Add time features, frequency encodings, and historical card, address, and email aggregates one group at a time. Use training-only statistics and strictly earlier training transactions for lookback features. Compare against the stronger transaction-feature baseline on both development folds.
- [x] **Model comparison.** Reproduce the benchmark under the project protocol. Compare XGBoost, LightGBM, and CatBoost on the same folds and features. Use a seeded Optuna study per model with a logged trial or time budget. Tune against mean development ROC-AUC, then apply the existing fold and fit checks. Try averaging and stacking after standalone results are recorded.
- [x] **Evaluation.** On development predictions, test calibration with a reliability plot and Brier score. Compare review thresholds using explicit assumptions about missed-fraud and review costs, plus the 1% review-budget example. Freeze the recipe, calibration, and threshold before the final holdout. Report ranking, calibration, false positives and negatives, and performance by time window. If fitting a calibrator, use chronological out-of-fold scores inside the training period for each development fold.
- [x] **Explainability.** Use SHAP on the selected model for a global summary and a few flagged or missed transactions. Describe which features influenced each prediction. If an ensemble wins, explain its combination rule and identify which constituent model each SHAP plot explains.
- [x] **Polish.** Write a README with the problem, setup, reproducible training and scoring commands, and verified results. Generate the submission file. An inference API or demo is optional after the reproducible workflow is complete.

Start each session at the first open milestone. Record completed work in [log.md](log.md), measured scores in [results.md](results.md), and plain-language decisions in [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md).

## Project structure

Use the [standalone EDA notebook](notebooks/000_exploratory_data_analysis.ipynb) for the verified writeup. Every experiment run gets its own independently executable notebook under `notebooks/`, named with its run ID and a short description, such as `001_logistic_regression.ipynb`. A run can evaluate both development folds, with each fold logged separately. A rerun that verifies the same experiment uses the same notebook. A change to the experiment gets a new run ID and notebook.

Each run notebook must:

- Start with the question being tested and why it matters. Show the input paths, package requirements, seed, feature set, split boundaries, and compute device.
- Run from top to bottom in a clean kernel using the declared dataset and dependencies. Include the full workflow from loading data to reporting metrics. Shared project helpers are fine. Each notebook must be independent of other notebooks, their kernel state, and their generated outputs.
- Use short Markdown explanations and readable code comments to explain key decisions and sanity checks in plain language.
- Include labeled graphs where they help explain the result. Use precision–recall curves for baseline evaluation, learning curves when diagnosing boosting, and time or calibration plots when those are the focus. Include a small metrics table and a plain-language takeaway.
- Save the verified outputs for readers and link the notebook from [results.md](results.md). Reusable scripts and cloud launchers can support execution while each run keeps its own notebook.

```text
project.md                   Learning plan and evaluation protocol
ieee-fraud-detection-data/    Local input CSVs and current EDA notebook
notebooks/                   One independently executable notebook per run
src/fraud/
  data.py                    Load tables, join on TransactionID, split by time
  features.py                Build features with explicit history cutoffs
  train.py                   Train, score, and save results
  predict.py                 Score test rows and write a Kaggle submission
experiments/
  results.csv                One row per run with scores, settings, and runtime
artifacts/                   Generated models and predictions
```

Set the data directory and compute device at runtime. Keep the raw CSVs, cached feature matrices, and generated models out of Git. Add a cloud-specific launcher when there is a run to justify it. Save the exact feature set, data cutoffs, package versions, seed, metrics, elapsed time, and run ID so we can reproduce a result.

## How we'll train and compare

1. **Run the checks needed for the baseline.** Check the label, input missingness, and time range before saving splits. After the baseline, finish the EDA writeup. Plot payment count and fraud rate by elapsed week and amount bucket. Join the identity table by `TransactionID` and measure coverage. Check key uniqueness, missing values, and the train/test identity column names. Write down one hypothesis to test.
2. **Set aside a final holdout.** Sort labeled payments by `TransactionDT`, breaking ties with `TransactionID`. Reserve the last 25% as a starting point based on the benchmark notebook. Save the exact transaction IDs from the benchmark's positional split before training. Verify whether they match the chronological holdout and use the benchmark IDs for the primary comparison. If the boundaries differ, keep the chronological result as a separate evaluation and ensure development excludes all benchmark holdout IDs. Within the earlier 75%, use two expanding-window development folds: train on earlier payments and score on the next block. Split the first 75% into periods bounded at 50%, 62.5%, and 75% of the full dataset. Train on 0–50% and validate on 50–62.5%, then train on 0–62.5% and validate on 62.5–75%. Persist boundaries and row IDs, keeping equal timestamps together for our protocol. Use development scores for feature selection, tuning, and early stopping. Choose the final candidates and tree counts on those folds before scoring the holdout.
3. **Build simple baselines.** Record the always-non-fraud accuracy and fraud recall. Fit logistic regression with the amount and a few understandable features such as product code. Then train XGBoost with those same inputs and compare. Use the original class distribution initially. Try class weighting later as a measured experiment, since it may change ranking and alert precision.
4. **Reproduce the benchmark.** Run the notebook's XGBoost stages with a compatible environment. Record the score before and after adding its approximate customer identifier and group features, plus any separate post-processing result. The notebook reports 0.9472 local ROC-AUC on its 75/25 setup after adding the customer features. Treat this as a reproduction reference until we measure it ourselves. The original combines data across batches for some frequency encodings and group statistics. Document those assumptions and the notebook's reported result for context. Apply the training-only feature rule to every evaluation we run. For the primary comparison, rerun a benchmark-derived version under the same time rules as our model. Log any compatibility edits and differences in how features are computed.
5. **Try to beat it with better history features.** Start with identity coverage and categories, then add card/address frequency, payment velocity, and time since the last payment for grouped card/address keys. For example, count earlier payments for that key within the past day. Try the benchmark's approximate customer identifier and `D`-column transforms as separate experiments. Include an XGBoost run with the original anonymous transaction features, including the V columns, before adding these engineered features. Add each block to that stronger baseline and record the ROC-AUC change on both development folds. Compare scores for payments with and without prior history. Only then tune XGBoost depth, learning rate, and regularization. Follow the model and ensemble sequence below.
6. **Freeze and evaluate.** Freeze one challenger and the benchmark recipe before opening the reserved period. Fit them on the earlier data and score the same reserved transactions. Report the ROC-AUC difference, average precision, fraud recall at the review budget, and results by time window. Use the unrounded holdout ROC-AUC to check whether we surpassed 0.9472. Also report whether we beat the benchmark rerun under the shared protocol. If the candidate falls short, record the result and continue iterating on the development folds. Treat subsequent scores on the original holdout as exploratory. A new final claim requires an independent evaluation period, if one becomes available. Then refit the chosen recipe on all labeled data and create a test submission with one probability per `TransactionID`, in sample-submission order.

**Time rule for the primary comparison.** Fit encodings and aggregations on the training portion of each fold. For history features, use only training transactions that precede the row being scored. Exclude the current row and rows with the same timestamp unless their order is known. Start with history features that use amounts and counts. Historical fraud labels would require knowing when those labels became available, which is harder to establish from the CSVs.

## Model and ensemble sequence

1. **Logistic regression.** Start on CPU with amount and product code. Fit imputation, scaling, and one-hot encoding on each training fold. Save validation probabilities as the reference.
2. **XGBoost.** Use the same starting inputs and folds, then expand to the stronger transaction feature set and test the feature blocks above. Use early stopping during development.
3. **LightGBM, then CatBoost.** Compare XGBoost, LightGBM, and CatBoost on the same rows and the same broader feature set, with model-appropriate categorical handling. Record each standalone ROC-AUC and apply the same development checks.
4. **Average the predictions.** Evaluate an equal-weight average of eligible tree models on the same validation rows. Use it as the reference for deciding whether chaining adds value.
5. **Try chaining through stacking.** Train a second logistic regression using the first-stage models' predicted probabilities as its inputs. For each development fold, generate its training inputs using additional expanding time splits entirely inside that fold's training period. Every stacking training score must come from a model fitted on earlier transactions. Refit the first-stage models on the full outer training period, generate their scores for the outer validation period, and apply the fitted second stage. Compare the stack against the strongest standalone model and the simple average. Keep the stack only if it improves ROC-AUC on both development folds against both references and clears the promotion checks. Keep the simpler model when a gain comes from only one period.

Use the same saved transaction IDs throughout. Select the model or ensemble on the development folds and freeze its recipe before opening the final holdout.

## Overfitting and underfitting checks

Apply these checks on both development folds before opening the final holdout. Resolve split integrity and promotion failures before advancing. Use training performance and learning curves to diagnose fit. Save training and validation ROC-AUC and average precision for every run. For boosting, also save the learning curves and the best iteration on each fold. Compute the training and validation metrics at the same iteration.

| Check | Pass condition | Action if it fails |
|---|---|---|
| Split and feature integrity | Training and validation IDs are disjoint, training timestamps precede validation timestamps, and fitted encodings and historical features obey the time rule above. | Invalidate the run and fix the split or feature pipeline. |
| Underfitting | A candidate for the final round must beat the logistic regression baseline on validation ROC-AUC in both folds. Use the training score and learning curve to check whether the model is struggling to learn. | If both scores are weak, inspect feature coverage and learning curves, then test more useful features or more capacity. If training is strong but validation is weak, investigate overfitting or time drift. |
| Train-to-validation gap | A training ROC-AUC more than 0.03 above validation ROC-AUC on either fold triggers a review before promotion. | Compare a simpler configuration on the same folds using earlier stopping, shallower trees, or stronger regularization. Examine changes in fraud prevalence and feature coverage across periods. Record whether the simpler model improves validation and why the candidate advances or stays behind. |
| Improvement across time | A proposed replacement must improve mean validation ROC-AUC over the current candidate, with no drop greater than 0.002 on either fold. Report average precision and recall at the 1% review budget on both folds. | Keep the current candidate and investigate the weaker period before promoting the change. |

The 0.03 gap is a review trigger and the 0.002 fold tolerance is a promotion threshold. Both use absolute ROC-AUC units. Freeze them before candidate selection. If time drift makes a threshold unsuitable, document the evidence and any revision using development results before opening the holdout. The final success criterion remains ROC-AUC strictly greater than 0.9472 on the benchmark holdout.

## Local CPU, Kaggle GPU, or Modal GPU?

| Environment | Use it for | Decision |
|---|---|---|
| Local Mac CPU | EDA, logistic regression, feature development, and the first XGBoost baseline | Start here. Read selected columns and use a small chronological subset for quick code checks if needed. Score the actual experiments on the agreed folds. |
| Kaggle GPU | First full-data GPU run and a small tuning sweep | Try this first when tree fitting becomes slow. Attach the competition data in Kaggle. Start with one GPU from the T4×2 accelerator. Availability and quota apply. [Kaggle accelerator announcement](https://www.kaggle.com/product-announcements/735239) Check the runtime's actual GPU and XGBoost/CUDA compatibility. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) |
| Modal GPU | Repeatable training jobs from the repo, with explicit GPU choice and persisted artifacts | Use it if Kaggle limits become a bottleneck or we need repeatable remote runs. Start with a single L4, pinned dependencies, a volume for inputs and outputs, and an explicit timeout. Verify competition data terms before uploading inputs. Estimate GPU, CPU, memory, and storage costs from a short run and agree on a spend limit before launching a paid sweep. [GPU docs](https://modal.com/docs/guide/gpu) · [Volumes](https://modal.com/docs/guide/volumes) · [Pricing](https://modal.com/pricing) |

For a compatible recent XGBoost build, use `tree_method="hist"` and switch between `device="cpu"` and `device="cuda"`. Check the installed XGBoost version and CUDA requirements first. Run the same fold and feature matrix once on CPU and once on the cloud GPU. Record preprocessing time, fit time, total runtime, and scores. A GPU speeds up supported training operations. Our pandas CSV loading, joins, and feature generation still run on CPU, so measure those separately before deciding whether to move more work. [XGBoost GPU support](https://xgboost.readthedocs.io/en/stable/gpu/)

## First work session

- Check the baseline inputs, save the benchmark holdout IDs and chronological development folds, and verify the split boundaries.
- Before fitting, write down why amount or product code might help. Fit logistic regression locally and record the seed, training and validation ROC-AUC, and average precision.
- Add the run to [results.md](results.md) and explain what the scores suggest in plain language.
