# Original benchmark replication

This record covers a separate reproduction of the supplied XGBoost notebook. The benchmark uses batch-wide feature construction and the scored final quarter for early stopping. It is separate from the strict forward-in-time experiments in [results.md](../results.md).

## References in the supplied notebook

| Source | ROC-AUC |
|---|---:|
| Narrative above the enhanced model's local validation cell | 0.9472 |
| Stored enhanced-model training output, XGBoost 0.90, iteration 481 | 0.947866 |

These numbers were already embedded in the supplied notebook. The original metadata records Python 3.6.6 and names a Tesla K80 accelerator.

## Execution attempts

- The [private unchanged notebook](https://www.kaggle.com/code/shrutidoshi94/ieee-fraud-as-is-benchmark-replication) ran on Kaggle GPU and stopped before training at the first plot because `X_train` was undefined.
- The [private compatibility replay](https://www.kaggle.com/code/shrutidoshi94/ieee-fraud-benchmark-compatibility) first reported a missing legacy input path. Version 2 discovers the competition mount under `/kaggle/input`.

The replay removes notebook timing magics, replaces the removed NumPy string alias, makes column fills explicit, and uses the current XGBoost GPU and early-stopping API. It keeps the benchmark's feature recipes, row-position split, and early stopping on the scored fold. It stops after the enhanced model's local validation cell and records the ROC-AUC from predictions at the selected iteration. The later enhanced-model submission and leaderboard cells are outside this replay.

## Measured result

Compatibility replay version 2 completed on a Kaggle NVIDIA T4 GPU with Python 3.13.16, XGBoost 3.4.1, pandas 2.3.3, and NumPy 2.1.3. ROC-AUC recomputed from validation predictions was **0.9477455403110484** at best iteration **473** (zero-based). The scored split contained **147,635** rows, including **5,100** fraud labels, from transaction ID **3429905** through **3577539**. The downloaded metrics matched the execution log.

The replay surpassed the notebook's narrative value of 0.9472 by **0.00054554** and fell **0.00012046** below its saved XGBoost 0.90 trace. This verifies a close reproduction under the benchmark's evaluation protocol with current dependencies. The unchanged notebook attempt produced no ROC-AUC.

## Recreate the replay notebook

```sh
mkdir -p artifacts/benchmark_replication
python scripts/prepare_benchmark_replication.py \
  "xgb-fraud-with-magic-0-9600(Benchmark Solution).ipynb" \
  artifacts/benchmark_replication/compatibility.ipynb
```

The script checks the supplied notebook's SHA-256 before making cell-indexed changes. On Kaggle, attach the `ieee-fraud-detection` competition files and enable the NVIDIA T4 accelerator. The clean replay produces `benchmark_replication_metrics.json` after the validation checkpoint.

## Batch-protocol challenger

[Run 023](../notebooks/023_benchmark_batch_challenger.ipynb) rebuilt the same 263 benchmark features. It used the earlier 62.5% of rows for initial fitting and the next 12.5% to choose 584 XGBoost trees and search 66 blend weights. The frozen weights were **40% XGBoost, 10% shared LightGBM, and 50% customer-history hybrid**. The hybrid used the matched specialist for transactions with prior matching history and the shared model otherwise. After selection, the components were refit on the first 75% and scored on the final quarter.

| Final-quarter comparison | ROC-AUC | Average precision |
|---|---:|---:|
| Compatibility replay | 0.94774554 | — |
| Run 023 XGBoost with earlier-selected tree count | 0.94669038 | 0.66855596 |
| Run 023 frozen blend | **0.94898356** | **0.67457875** |

The blend gained **0.00123802 ROC-AUC** over the compatibility replay. The [private Kaggle run](https://www.kaggle.com/code/shrutidoshi94/ieee-fraud-benchmark-batch-challenger/1) completed, and ROC-AUC and average precision were independently recomputed from its 147,635 prediction rows. This is an exploratory result under the same batch-feature protocol on the previously evaluated quarter.
