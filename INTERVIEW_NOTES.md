# Payment fraud classifier interview notes

[Project plan](project.md) · [Run results](results.md) · [Progress log](log.md)

## Why I split by time

I want to measure how well a model trained on earlier payments ranks fraud in later payments. A random split would mix time periods and could put later activity from the same card or account in training while evaluating an earlier payment. I use expanding time windows for model selection and reserve the benchmark's exact holdout transactions for the final comparison. This also gives me a way to check whether gains persist across periods as fraud patterns change.

## Why I report precision–recall metrics

Only 3.50% of labeled payments are fraud. Precision tells me what share of flagged payments are fraudulent, and recall tells me what share of all fraud the flags catch. I report average precision as the summary of the precision–recall trade-off across thresholds. A random ranking would have average precision near the fraud prevalence on a large evaluation set, so I report each fold's prevalence alongside it. ROC-AUC remains the benchmark comparison metric, with a target strictly above 0.9472. Recall among the highest-scored 1% connects model performance to a fixed review budget.

## What leaked in the first attempt

The first logistic regression and XGBoost runs passed the forward-in-time split checks. The first leakage risk I identified came from reviewing the supplied benchmark. It computes some frequencies and group statistics across batches. If a count includes transactions after the one being scored, it uses information unavailable to a live classifier. That same calculation can fit a competition setup where an entire unlabeled batch is available at once. The benchmark also uses its final-quarter labels for early stopping. We use earlier development windows for that choice and keep final-quarter labels out of model selection. For the live comparison, I plan to fit encoders inside each training fold and use only earlier transactions for rolling counts. If I find leakage in my own pipeline, I’ll record the feature, what future information it used, and the score before and after the fix.

## What surprised me

The class counts made the weakness of accuracy concrete. Of 590,540 payments, 20,663 were labeled fraud. Predicting every payment as legitimate would score 96.50% accuracy and catch zero fraudulent payments. That gave me a reason to look at how many fraud cases the model surfaces within a realistic review budget.

## What the first model comparison taught me

On the same two inputs, XGBoost improved ROC-AUC on both development folds. Average precision fell from 0.1292 to 0.1203 on the second fold. Improvements in overall ranking can coexist with weaker retrieval of the rare fraud class. I kept both metrics so I could see that tradeoff.
