# Repository instructions

## Start here

- Work in this local checkout. Read [project.md](docs/project.md) for the evaluation protocol and [log.md](docs/log.md) for the next open milestone.
- Read [results.md](docs/results.md) before comparing models. Use the private interview notes outside this checkout to capture decisions the project owner can explain in an interview.

## Experiments

- Use forward-in-time validation for every experiment, including inner splits for tuning, early stopping, calibration, and stacking. Check that training and validation IDs are disjoint and that the latest training timestamp precedes the earliest validation timestamp.
- Fit encoders, scalers, and aggregations on training data only. For historical features, use strictly earlier training transactions. Set and log a random seed for every experiment.
- Create one independently executable notebook under `notebooks/` per run. Use a run ID and descriptive name. Declare inputs, dependencies, split, features, device, and seed. Explain key decisions in plain language and include labeled plots where they clarify results. Each notebook must run from a clean kernel without depending on outputs from another notebook.
- Add a test or executable sanity check for every pipeline step. Rerun the notebook from a clean kernel before recording a result as verified. Record ROC-AUC and average precision per fold and link the notebook in [results.md](docs/results.md). Log what was checked in [log.md](docs/log.md).
- Tune on the chronological development folds. Freeze the model, feature recipe, and decision policy before evaluating on the final holdout. Compare improvements under the same forward-in-time protocol. Reserve a fresh evaluation period for any new final claim.

## Close each session

- Update the progress log with completed work and the next step. Explain what changed, why, how it was checked, and what the result means. Give the project owner enough context to rerun the work and explain it aloud. Walk through the change if asked.
- Commit and push coherent changes after each verified milestone or experiment. Stage only the files intended for that change. Keep raw competition data, credentials, local environments, and generated model artifacts out of Git.
