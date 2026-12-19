# Payment fraud classifier results

[Evaluation protocol](project.md) · [Progress log](log.md)

## Reference scores

| Reference | Evaluation data | ROC-AUC | Accuracy | Fraud recall | Status |
|---|---|---:|---:|---:|---|
| Predict non-fraud for every payment | All 590,540 labeled payments | — | 96.50% | 0% | Calculated from label counts |
| Supplied XGBoost benchmark | Notebook's local 75/25 split | 0.9472 | — | — | Reported by notebook, reproduction pending |

Success requires unrounded ROC-AUC above **0.9472** on the benchmark holdout. The supplied notebook uses its final quarter for early stopping and fits some features across batches. Our own final-quarter labels are reserved for one evaluation after model selection.

## Development runs

Each row reports a run on one forward-in-time fold. Link each run to its independently executable notebook. Add links to saved configuration and predictions when available.

| Run ID | Model and feature set | Fold | Device | Train ROC-AUC | Validation ROC-AUC | Validation average precision | Recall at top 1% | Runtime | Notebook, artifacts, and outcome |
|---|---|---|---|---:|---:|---:|---:|---|---|
| 001 | Logistic regression, amount and product | dev_1 | CPU | 0.7021 | 0.7252 | 0.0901 | 3.52% | 1.13 s | [Notebook](notebooks/001_logistic_regression.ipynb) |
| 001 | Logistic regression, amount and product | dev_2 | CPU | 0.7055 | 0.7643 | 0.1292 | 4.58% | 1.25 s | [Notebook](notebooks/001_logistic_regression.ipynb) |
| 002 | XGBoost, amount and product | dev_1 | CPU | 0.7401 | 0.7383 | 0.0951 | 4.13% | 15.06 s | [Notebook](notebooks/002_xgboost_basic.ipynb) |
| 002 | XGBoost, amount and product | dev_2 | CPU | 0.7397 | 0.7702 | 0.1203 | 3.90% | 6.37 s | [Notebook](notebooks/002_xgboost_basic.ipynb) |
| 003 | XGBoost, raw transaction features | dev_1 | CPU | 0.9276 | 0.8778 | 0.5006 | 25.43% | 22.30 s | [Notebook](notebooks/003_xgboost_raw.ipynb) |
| 003 | XGBoost, raw transaction features | dev_2 | CPU | 0.9222 | 0.9066 | 0.5964 | 22.95% | 27.70 s | [Notebook](notebooks/003_xgboost_raw.ipynb) |
| 004 | XGBoost, transaction and history features | dev_1 | CPU | 0.9500 | 0.8888 | 0.5246 | 26.16% | 45.99 s | [Notebook](notebooks/004_xgboost_history.ipynb) |
| 004 | XGBoost, transaction and history features | dev_2 | CPU | 0.9428 | 0.9160 | 0.6058 | 22.89% | 59.27 s | [Notebook](notebooks/004_xgboost_history.ipynb) |
| 005 | LightGBM, transaction and history features | dev_1 | CPU | 0.9996 | 0.9061 | 0.5745 | 26.69% | 119.59 s | [Notebook](notebooks/005_lightgbm_history.ipynb) |
| 005 | LightGBM, transaction and history features | dev_2 | CPU | 0.9987 | 0.9319 | 0.6501 | 22.99% | 151.91 s | [Notebook](notebooks/005_lightgbm_history.ipynb) |
| 006 | CatBoost, transaction and history features | dev_1 | CPU | 0.9100 | 0.8654 | 0.4927 | 25.85% | 87.15 s | [Notebook](notebooks/006_catboost_history.ipynb) |
| 006 | CatBoost, transaction and history features | dev_2 | CPU | 0.9037 | 0.8975 | 0.5782 | 22.89% | 112.39 s | [Notebook](notebooks/006_catboost_history.ipynb) |
| 007 | Benchmark-inspired XGBoost, past-only customer features | dev_1 | CPU | 0.9786 | 0.9027 | 0.5511 | 26.08% | 455.43 s | [Notebook](notebooks/007_benchmark_history.ipynb) |
| 007 | Benchmark-inspired XGBoost, past-only customer features | dev_2 | CPU | 0.9741 | 0.9297 | 0.6402 | 22.92% | 592.94 s | [Notebook](notebooks/007_benchmark_history.ipynb) |
| 008 | LightGBM, UID proxy and lean Optuna screen | dev_1 | CPU | 0.9451 | 0.8874 | 0.5248 | 26.00% | 43.87 s | [Notebook](notebooks/008_lightgbm_uid_optuna.ipynb) |
| 008 | LightGBM, UID proxy and lean Optuna screen | dev_2 | CPU | 0.9385 | 0.9146 | 0.6120 | 22.95% | 51.76 s | [Notebook](notebooks/008_lightgbm_uid_optuna.ipynb) |
| 011 | XGBoost, lean Optuna screen | dev_1 | CPU | 0.9398 | 0.8836 | 0.5106 | 25.89% | 45.80 s | [Notebook](notebooks/011_xgboost_optuna.ipynb) |
| 011 | XGBoost, lean Optuna screen | dev_2 | CPU | 0.9328 | 0.9096 | 0.5891 | 22.86% | 50.60 s | [Notebook](notebooks/011_xgboost_optuna.ipynb) |
| 012 | CatBoost, lean Optuna screen | dev_1 | CPU | 0.9014 | 0.8590 | 0.4730 | 25.66% | 97.82 s | [Notebook](notebooks/012_catboost_optuna.ipynb) |
| 012 | CatBoost, lean Optuna screen | dev_2 | CPU | 0.8953 | 0.8930 | 0.5673 | 22.76% | 122.67 s | [Notebook](notebooks/012_catboost_optuna.ipynb) |

LightGBM's 700-tree fit triggered the overfitting review on both folds. The train–validation gaps were 0.0936 and 0.0669. The lean CatBoost run had a smaller fit gap and lower validation ROC-AUC on both folds. These runs used different tree budgets. The two-preset Optuna screen also reduced the gap and lost validation ROC-AUC on both folds. Because it changed the feature set and tree budget together, it cannot isolate the effect of UID.

### Two-feature ensemble experiment

[Notebook 010](notebooks/010_basic_stacking.ipynb) retrains the first-stage models inside each chronological fold. The stack did not improve on standalone XGBoost in the first fold, and its second-fold gain over averaging was 0.000017 ROC-AUC. Keep the standalone approach for this feature set.

| Method | dev_1 ROC-AUC | dev_2 ROC-AUC |
|---|---:|---:|
| Logistic regression | 0.72520 | 0.76432 |
| XGBoost | 0.73832 | 0.77023 |
| Average | 0.73609 | 0.77330 |
| Stack | 0.73644 | 0.77332 |

### Controlled feature ablation

[Notebook 013](notebooks/013_feature_ablation.ipynb) fitted a fixed, seeded 120-tree LightGBM model with 234 benchmark-derived features, then removed one block at a time. The full model scored **0.89505 / 0.92068 ROC-AUC** and **0.54534 / 0.61775 average precision** on the two chronological development folds. Deltas are full minus ablated, so positive values favor keeping the block.

| Feature block restored | ROC-AUC delta, dev_1 | ROC-AUC delta, dev_2 | AP delta, dev_1 | AP delta, dev_2 |
|---|---:|---:|---:|---:|
| Customer proxy | +0.00184 | −0.00146 | +0.01705 | −0.00498 |
| Card, address, and email history | +0.00106 | −0.00174 | +0.00538 | −0.00937 |
| Identity | +0.00131 | −0.00038 | +0.00932 | −0.00091 |
| Time transforms | +0.00278 | −0.00213 | +0.00788 | +0.00059 |

Each group improved ROC-AUC on the earlier fold and reduced it on the later fold. No tested removal improved both windows or exceeded the frozen blend on either. Time transforms improved average precision in both windows, which shows why ROC-AUC and average precision should be read together. Effects apply to this compact recipe and its chosen feature groups. The experiment leaves the published benchmark's batch statistics, early stopping, and other recipe differences unquantified.

### Drift and training recency

[Notebook 014](notebooks/014_recency_and_drift.ipynb) reproduced the full-feature baseline from run 013, then compared two fixed alternatives on the same development rows. The 60-day window refitted feature statistics on the shorter training period. The 30-day half-life used all history and changed only the model's training weights.

| Training policy | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| All history | 0.89505 | 0.92068 | 0.54534 | 0.61775 |
| Last 60 days | 0.89358 | 0.91788 | 0.53082 | 0.60051 |
| All history, 30-day half-life | 0.89374 | 0.92444 | 0.53230 | 0.62499 |

Shortening the window lowered ROC-AUC on both folds. Recency weighting gained 0.00376 on the later fold and lost 0.00131 on the earlier fold. Neither policy improved both windows. The best later score remained below the frozen blend's 0.93535 on that fold.

Identity coverage rose from 16.09% to 20.36% and the share of transactions with a customer proxy seen in training rose from 38.60% to 42.50%. Fraud rose from 4.61% to 5.97% among unseen proxies and fell from 1.85% to 1.66% among seen proxies. Overall fraud rose from 3.54% to 4.14%. Those changes show shifts in which transactions had history and where fraud was concentrated. They are plausible contributors to the feature-effect reversal and are descriptive evidence. The final holdout features and labels were outside this experiment.

### Separate models by customer history

[Notebook 015](notebooks/015_customer_history_routing.ipynb) compared the shared all-history LightGBM with two specialists using identical model settings and validation IDs. A positive prior count under the approximate customer key routed a payment to the seen model. All other payments used the unseen model. The combined ranking used the specialists' raw scores.

| Cohort | Shared ROC-AUC, dev_1 | Routed ROC-AUC, dev_1 | Shared ROC-AUC, dev_2 | Routed ROC-AUC, dev_2 |
|---|---:|---:|---:|---:|
| All payments | 0.89505 | 0.88889 | 0.92068 | 0.91956 |
| Seen proxy | 0.88349 | 0.88845 | 0.90595 | 0.91967 |
| Unseen proxy | 0.88944 | 0.87728 | 0.91237 | 0.90463 |

The seen specialist improved within-cohort ROC-AUC on both folds. The unseen specialist and combined ranking lost ROC-AUC on both. Overall average precision also fell from 0.54534 to 0.51403 and from 0.61775 to 0.60640. Keep the shared model for overall ranking under this comparison. The benchmark holdout features and labels were excluded.

### Hybrid routing with earlier-data calibration

[Notebook 016](notebooks/016_calibrated_history_hybrid.ipynb) uses the seen-history specialist for matching payments and the shared model otherwise. Each sigmoid mapping was fitted to predictions from the last 20% of the corresponding outer training fold, generated by models trained on earlier rows. The models were then refitted on the full training fold with their calibrators frozen. The final holdout features and labels were excluded.

| Policy | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| Shared | 0.89505 | 0.92068 | 0.54534 | 0.61775 |
| Raw hybrid | 0.89641 | **0.92453** | 0.54242 | 0.62132 |
| Shared, calibrated by group | 0.89460 | 0.92089 | 0.54772 | 0.62017 |
| Calibrated hybrid | **0.89650** | 0.92435 | 0.54593 | 0.62488 |

The calibrated hybrid improved shared-model ROC-AUC by 0.00145 and 0.00367. Most of that lift came from routing to the seen specialist. Calibration changed hybrid ROC-AUC by +0.00008 and −0.00018, improved average precision on both folds, and increased Brier loss on the earlier fold (0.02224 to 0.02231) while reducing it on the later fold (0.02334 to 0.02332). Both hybrid variants remain below the frozen blend on both development windows.

### Calibrated hybrid component swap

[Notebook 017](notebooks/017_blend_component_swap.ipynb) joined the verified saved predictions for runs 005, 007, and 016 on exact development transaction IDs and labels. It held the XGBoost predictions and equal weights fixed. This evaluated a component swap without refitting the earlier models. The final holdout features and labels were excluded.

| Blend | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| Original LightGBM + XGBoost | **0.91035** | **0.93535** | **0.57738** | **0.65758** |
| Raw hybrid + XGBoost | 0.90421 | 0.92968 | 0.55764 | 0.63795 |
| Calibrated hybrid + XGBoost | 0.90443 | 0.92935 | 0.56059 | 0.63992 |

The calibrated swap lost 0.00591 and 0.00601 ROC-AUC. Keep the original blend. The hybrid uses a smaller LightGBM recipe, so these results measure the requested substitution and cannot isolate routing at equal training capacity.

### Matched-capacity hybrid component swap

[Notebook 018](notebooks/018_matched_capacity_hybrid_blend.ipynb) trained the customer-history specialist using the original all-V LightGBM features and 700-tree settings. The approximate customer key only routed payments. The shared branch reused the original outer development scores. Each calibration model learned from out-of-time scores inside its outer training fold. Both blends used the same XGBoost scores and 50/50 weights. Final holdout features and labels were excluded.

| Blend | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| Original LightGBM + XGBoost | **0.91035** | 0.93535 | 0.57738 | 0.65758 |
| Raw matched-capacity hybrid + XGBoost | 0.90705 | 0.93493 | 0.57123 | 0.65478 |
| Calibrated matched-capacity hybrid + XGBoost | 0.90904 | **0.93575** | **0.58557** | **0.66792** |

The calibrated swap lowered earlier-fold ROC-AUC by 0.00131 and raised later-fold ROC-AUC by 0.00040. Average precision increased by 0.00819 and 0.01034, and Brier loss decreased on both folds. The original blend retained higher mean development ROC-AUC. Relative to the smaller calibrated replacement in run 017, the matched-capacity version gained 0.00460 and 0.00641 ROC-AUC.

### Three-component blend with earlier-data weights

[Notebook 019](notebooks/019_tuned_three_component_blend.ipynb) used the earliest development training period to fit models (first 60%), calibrate the hybrid (next 20%), and tune the weights (last 20%). A 36-point grid selected weights of **40% original LightGBM, 20% XGBoost, and 40% calibrated 700-tree hybrid** by ROC-AUC. All three components had a minimum weight of 10%. The weights were frozen before applying them to the verified scores for both later development folds. The final holdout features and labels were excluded.

| Blend | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| Original 50/50 | **0.91035** | **0.93535** | 0.57738 | 0.65758 |
| Tuned three-component | 0.90972 | 0.93500 | **0.58624** | **0.66497** |
| Change | −0.00062 | −0.00036 | +0.00886 | +0.00738 |

The added component improved average precision on both development folds. ROC-AUC fell slightly on both, so the original remains the highest-ROC-AUC blend.

### Fine weight grid near the original blend

[Notebook 020](notebooks/020_fine_blend_weight_grid.ipynb) tested 120 one-point allocations near 50/50 on run 019's earlier tuning window. Hybrid weights ranged from 1% to 20% and each original component stayed between 40% and 50%. The selected allocation maximized earlier-window average precision among candidates that improved it and preserved or improved ROC-AUC. It was frozen at **40% original LightGBM, 40% XGBoost, and 20% calibrated 700-tree hybrid** before evaluating either development fold.

| Blend | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| Original 50/50 | 0.91035 | 0.93535 | 0.57738 | 0.65758 |
| Selected 40/40/20 | **0.91090** | **0.93622** | **0.58364** | **0.66373** |
| Change | +0.00056 | +0.00087 | +0.00625 | +0.00615 |

The selected blend improved both metrics on both development folds. Its hybrid weight reached the 20% search limit. Final holdout features and labels were excluded. The gains are development results.

### Expanded fine grid around 40/40/20

[Notebook 021](notebooks/021_expanded_blend_weight_grid.ipynb) compared 386 half-percentage-point allocations on the same earlier tuning window, with hybrid weight from 15% to 30% and each original component from 35% to 45%. It selected **35% original LightGBM, 35% XGBoost, and 30% calibrated hybrid** before evaluating either development fold. The selected hybrid weight reached the 30% search limit.

| Blend | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| Original 50/50 | 0.91035 | 0.93535 | 0.57738 | 0.65758 |
| 40/40/20 | **0.91090** | **0.93622** | 0.58364 | 0.66373 |
| Selected 35/35/30 | 0.91067 | 0.93599 | **0.58555** | **0.66533** |

Compared with 40/40/20, the selected blend gained 0.00191 and 0.00160 average precision and lost about 0.00023 ROC-AUC on each fold. It improved both metrics on both folds versus the original 50/50 blend. For the project's ROC-AUC objective, 40/40/20 remains the stronger development choice. The final holdout features and labels were excluded.

### Fine grid with the 40/40/20 ROC-AUC floor

[Notebook 022](notebooks/022_auc_floor_blend_grid.ipynb) tested 841 quarter-percentage-point allocations on the shared earlier tuning window, with 20%–30% hybrid and at most five percentage points between the original component weights. Of these, 803 improved earlier-window average precision and met the exact 40/40/20 ROC-AUC floor. The highest-AP eligible blend, **34.75% original LightGBM, 35.25% XGBoost, and 30% calibrated hybrid**, was frozen before checking the development folds.

| Blend | ROC-AUC, dev_1 | ROC-AUC, dev_2 | Average precision, dev_1 | Average precision, dev_2 |
|---|---:|---:|---:|---:|
| 40/40/20 | **0.910905** | **0.936223** | 0.583635 | 0.663727 |
| Selected 34.75/35.25/30 | 0.910672 | 0.935998 | **0.585534** | **0.665353** |
| Change | −0.000233 | −0.000225 | +0.001899 | +0.001626 |

The earlier-data constraint did not carry forward. The selected blend improved average precision and lost a small amount of ROC-AUC on both folds, so it failed the requested no-loss criterion and 40/40/20 remains the ROC-AUC choice. Only the frozen selection was scored on the development folds. The final holdout features and labels were excluded.

### Frozen challenger selection

The equal-weight average of runs 005 and 007 scored **0.91035** and **0.93535** ROC-AUC on the two development folds. Average precision was **0.57738** and **0.65758**. The blend was selected before inspecting any final holdout predictions. The later Optuna screens were development-only checks and did not change it. Both constituents triggered the fit-gap review. The lower-capacity models ranked worse on both folds, and blending improved both validation scores over the strongest standalone model.

## Final holdout

The [frozen evaluation notebook](notebooks/009_frozen_holdout.ipynb) uses the exact 147,635-row benchmark holdout (transaction IDs 3429905–3577539). The challenger was selected on development folds and evaluated once.

| Holdout result | ROC-AUC |
|---|---:|
| Frozen equal-weight blend | **0.923843682012743** |
| Past-only benchmark-inspired XGBoost | 0.916371239399748 |
| Supplied notebook, reported with batch features and holdout early stopping | 0.9472 |

The blend improved on the past-only comparator by **0.007472442612994**. It fell **0.023356317987257** below the project target. The target was not met. Any future scores on these same transactions are exploratory.

Average precision was **0.5777** at **3.45%** fraud prevalence. Reviewing the top 1% (1,477 payments) would have caught **25.61%** of fraud at **88.42%** precision. These figures describe the labeled holdout.

The sigmoid calibration raised Brier loss on the second development fold (0.02239 versus 0.02188), so the frozen policy used raw scores. Holdout Brier loss was 0.02078. At the illustrative cost threshold of 0.051435, the model flagged 17,770 payments, including 4,034 labeled fraud and 13,736 labeled non-fraud. It missed 1,066 labeled frauds. With costs of 1 per review and 25 per missed fraud, the holdout cost was 44,420 units. The cost threshold and 1% review budget answer different operational questions.

## Kaggle submissions

Run 009 generated `artifacts/009/submission.csv` locally. All 506,691 rows match the sample submission IDs and order, and every score is in [0, 1]. A Kaggle upload and leaderboard score have not been recorded.
