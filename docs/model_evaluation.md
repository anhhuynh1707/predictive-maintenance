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

## Assigned v4 results

All five frozen representatives scored the same 1,500 held-out records, including 51 failures. The table shows sample standard deviation across the three training folds and test classification metrics at each representative's validation-selected threshold.

| Frozen candidate | Training fold PR area | Validation PR area | Test PR area | Test ROC area | Test accuracy | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted gradient-boosted trees | 0.7824 ± 0.1035 | 0.8606 | 0.7628 | 0.9540 | 0.9353 | 0.3357 | 0.9216 | 0.4921 |
| Engineered logistic regression | 0.3667 ± 0.0553 | 0.4184 | 0.3997 | 0.8221 | 0.9387 | 0.2747 | 0.4902 | 0.3521 |
| Majority baseline | 0.0339 ± 0.0000 | 0.0340 | 0.0340 | 0.5000 | 0.9660 | 0.0000 | 0.0000 | 0.0000 |
| Multilayer perceptron | 0.7237 ± 0.1102 | 0.6841 | 0.5352 | 0.9385 | 0.9340 | 0.3065 | 0.7451 | 0.4343 |
| Weighted random forest | 0.7922 ± 0.0579 | 0.8120 | 0.7409 | 0.9705 | 0.9347 | 0.3309 | 0.9020 | 0.4842 |

Validation PR area selected `assigned-v4-gradient-boosted-trees-weighted`. The threshold `0.6535234482646377` caught 48 of 51 failures while alerting on 67 of 1,449 non-failures in validation (4.62%). It caught 47 of 51 failures and alerted on 93 of 1,449 non-failures in test (6.42%). The higher test false-positive rate leaves the 5% budget demonstrated only on validation. The threshold remains frozen at the validation value. The majority baseline's 96.6% accuracy corresponds to issuing zero alerts and finding zero failures.
