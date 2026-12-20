# Payment fraud classifier interview notes

[Project plan](project.md) · [Run results](results.md) · [Progress log](log.md)

## Why I split by time

I want to measure how well a model trained on earlier payments ranks fraud in later payments. A random split would mix time periods and could put later activity from the same card or account in training while evaluating an earlier payment. I use expanding time windows for model selection and reserve the benchmark's exact holdout transactions for the final comparison. This also gives me a way to check whether gains persist across periods as fraud patterns change.

## Why I report precision–recall metrics

Only 3.50% of labeled payments are fraud. Precision tells me what share of flagged payments are fraudulent, and recall tells me what share of all fraud the flags catch. I report average precision as the summary of the precision–recall trade-off across thresholds. A random ranking would have average precision near the fraud prevalence on a large evaluation set, so I report each fold's prevalence alongside it. ROC-AUC summarizes how well the model ranks fraud above non-fraud. Recall among the highest-scored 1% connects model performance to a fixed review budget.

## What leaked in the first attempt

I checked for leakage by asking what the system would know at the moment of payment. Historical counts use earlier training transactions, encoders are fitted inside each training fold, and early stopping uses development windows. I froze the final recipe before scoring the final quarter.

## What surprised me

The class counts made the weakness of accuracy concrete. Of 590,540 payments, 20,663 were labeled fraud. Predicting every payment as legitimate would score 96.50% accuracy and catch zero fraudulent payments. That gave me a reason to look at how many fraud cases the model surfaces within a realistic review budget.

## What the first model comparison taught me

On the same two inputs, XGBoost improved ROC-AUC on both development folds. Average precision fell from 0.1292 to 0.1203 on the second fold. Improvements in overall ranking can coexist with weaker retrieval of the rare fraud class. I kept both metrics so I could see that tradeoff.

## Why I chose the blend and what the holdout showed

The simple average of LightGBM and past-only XGBoost improved ROC-AUC on both development windows. I froze it before evaluating the final quarter. It scored 0.92384 ROC-AUC, about 0.00747 above the past-only XGBoost comparator.

I evaluated a sigmoid calibration on a later development window. It raised Brier loss, so I kept the raw scores. Ranking these scores was still useful. Reviewing 1% of holdout payments would have caught 25.61% of labeled fraud. A different, cost-based threshold flagged more payments and caught more fraud under the example costs.

## What the feature ablation taught me

I fixed the model settings and removed one block at a time. Every block improved ROC-AUC in the earlier window and reduced it in the later window. Time transforms still improved average precision in both. That made me cautious about promoting features based on a single time window or attributing the benchmark gap to one feature group.
