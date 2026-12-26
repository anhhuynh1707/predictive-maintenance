# Model evaluation and alert policy

The assigned data has 10,000 synthetic equipment snapshots and 339 records labeled as failures. The target is the declared same-row failure flag. Equipment history and failure timestamps are unavailable, so forward-chaining, lead-time measurement, and alerts per equipment-hour do not apply to this data. The streaming replay clock measures pipeline behavior separately.

The development pipeline uses three stratified training folds. In each fold, the scorer fits all preprocessing and model stages on the other folds and emits a positive-class probability for each out-of-fold record. Evaluation verifies that every candidate scored the same event IDs, labels, and folds. It computes failure-class precision–recall area for each fold and retains the mean and sample standard deviation. Choose the configuration with the largest mean within each model family and break ties by candidate identifier. The majority reference provides context for class imbalance. It has no deployable model version.

Evaluate those family representatives on the separate validation split. Among deployable models, choose the one with the highest validation PR area. If candidates tie, prefer the larger mean training fold PR area, then the lexicographically first candidate identifier. For each representative, choose an inclusive probability threshold that maximizes recall under a 5% validation false-positive rate budget. That budget is a demonstration assumption about alerts among non-failure records. Break ties in recall by higher precision and then by higher threshold. Keep equal scores together and use the exact positive-class probability to trigger an alert when the score meets or exceeds its threshold.

The write-once `artifacts/evaluation/threshold.json` records all family decisions, the selected model version, its threshold, and the train and validation identifiers used to check overlap. Test scoring starts after the policy file has been created. The test run evaluates the same frozen candidates and thresholds on the same held-out records. It records the policy SHA-256, failure-class precision, recall and F1, accuracy, PR and ROC areas, and the confusion matrix ordered as actual non-failure and failure by predicted no alert and alert. Test performance can reveal differences in generalization and does not revise the model or threshold.

PR area is the area under the stepwise precision–recall curve, also called average precision. Ties form one point. The majority reference has PR area equal to failure prevalence and ROC area 0.5 when it emits a constant probability. ROC area uses trapezoidal integration. When a policy emits no alerts, report precision and F1 as zero. Test false-positive rate can fall above the validation assumption due to sampling variation.

`artifacts/evaluation/evaluation.json` and the five evaluation figures contain the executed results. Synthetic fixtures test tied scores, metrics, alert budgets, write-once freezing, candidate coverage, leakage checks, and the holdout test boundary. These fixture scores are not assignment results.

## Reproduce the two-stage Spark evaluation

Run these commands from the project root after the default `assigned-v4` development training run. Change the output paths to start a new experiment. The freeze command reads only the OOF and validation Parquet directories. The test command checks the frozen policy and development registry fingerprint before opening `artifacts/splits/test`.

```bash
python -m deployment.evaluate freeze-spark
python -m deployment.evaluate test-spark
```

The test command loads the fitted Spark pipeline for each frozen representative and writes one Parquet score per candidate and held-out event. It uses the baseline's registered constant, with no model fit. It then reads those scores to create `artifacts/evaluation/evaluation.json` and the five plots. Use the report summary for analysis and keep event-level scores out of the submission archive.
