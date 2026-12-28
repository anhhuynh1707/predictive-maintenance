# Predictive Maintenance management report

**Project complete and approved for submission.** The PySpark application classifies sensor snapshots and sends above-threshold scores to a maintenance inbox. All nine mandatory acceptance gates passed. The submission deadline is January 10, 2027. [Independent QA report](QA_REPORT.md)

## Environment and source

The project ran on one Apple M2 Mac with 8 GB of RAM, native Python 3.11.14, Temurin JDK 17.0.21.1, PySpark 4.0.2, and JupyterLab 4.4.10. Hadoop 3.5.0 ran with one DataNode. Spark used `local[2]` for model development and two standalone worker processes for the HDFS scoring benchmark. [Environment and executor evidence](environment_report.md)

The assigned Kaggle v4 file matches the published UCI AI4I sensor snapshots after normalizing the CSV byte-order mark. It contains 10,000 records, 339 declared failures, and no recurring equipment IDs or observed event or failure times. The target is the declared same-row failure flag. Replay event times are simulated. Evaluation measures classification and service delivery latency. [Dataset and fields](data_dictionary.md)

## Frozen model and held-out results

Ten candidates covered a majority baseline, logistic regression, random forest, gradient-boosted trees, and a multilayer perceptron. Each candidate produced train-only scores across three stratified folds. Validation selected weighted gradient-boosted trees and froze the inclusive threshold at `0.6535234482646377` before the test split was scored. [Training and registry](model_training.md) · [Evaluation protocol and all model results](model_evaluation.md)

| Held-out measure | Result |
| --- | ---: |
| Rows and failures | 1,500 and 51 |
| PR AUC, measured as average precision | 0.7628 |
| ROC AUC | 0.9540 |
| Accuracy | 0.9353 |
| Failure precision / recall / F1 | 0.3357 / 0.9216 / 0.4921 |
| True negatives / false positives / false negatives / true positives | 1,356 / 93 / 4 / 47 |

The false-positive rate was 4.62% in validation and 6.42% on holdout. The 5% operating budget was applied during validation and the threshold stayed fixed for the test and deployment runs.

## Deployment and performance

Spark wrote and read back all 10,000 cleaned records on HDFS. A row-by-row comparison found zero differences from local Parquet. The full HDFS scoring run processed 1,501 inputs including one duplicate, persisted 1,500 predictions and 140 alerts, and matched batch scores exactly. Restart preserved the query identity and the operator acknowledgement. [Ingestion and HDFS audit](data_quality_report.md) · [Streaming operation and recovery](streaming_architecture.md)

| Repeated HDFS replay | Baseline | Four-file admission |
| --- | ---: | ---: |
| Median p50 publish-to-commit latency | 3.855 s | 1.385 s |
| Median p95 publish-to-commit latency | 7.620 s | 2.085 s |
| Median sustained throughput | 9.86 rows/s | 23.65 rows/s |
| Median peak backlog | 78 rows | 66 rows |

Both executors completed scoring tasks. All eight replay runs used the same frozen model and 96 held-out records, with the same probabilities and five alerts per run. In a separate synthetic join, salting reduced the largest partition from 90.94% to 17.61% of output rows and increased elapsed time. The benchmark measures this single-host workload with a driver-side SQLite sink. [Replay and skew benchmark](performance_report.md)

## Phase and agent contributions

| Phase or role | Contribution | Gate status |
| --- | --- | --- |
| `phase0_environment_data` | Verified the assigned CSV, pinned environment, fresh Jupyter kernel, and Spark local and HDFS smoke tests. | PASS |
| `phase1_ingestion_cleaning` | Implemented traceable validation and Parquet publication. Verified row reconciliation and HDFS read-back. | PASS |
| `phase2_features_splitting` | Implemented the feature allowlist, deterministic stratified splits and folds, and leakage checks. | PASS |
| `phase3_model_training` | Trained the candidates, persisted development scores, and reloaded nine Spark pipelines. | PASS |
| `phase4_evaluation_threshold` | Froze the selected model and threshold, scored five model families on holdout, and generated five charts. | PASS |
| `phase5_streaming_alerting` | Built checkpointed scoring, atomic replay, idempotent alerts, and the dashboard. Adapted the runbook to the actual release. | PASS |
| `phase6_benchmark_optimization` | Executed eight HDFS replays, recorded executor participation, and compared offline skew strategies. | PASS |
| `phase7_packaging_submission` | Delivered the executed Jupyter notebook, five-page PDF report, operator runbook, and portable archive builder. | PASS |
| `independent_testing_qa` | Audited all nine gates, including an independent fresh-kernel run, unpacked model reload, HDFS restart and graceful shutdown. | PASS |
| `project_manager` | Integrated the phase branches, verified the full HDFS replay, and audited the published payload against the QA candidate. | PASS |

The 13 regression tests passed. The independent unpacked CLI produced 96 scores and five alerts, then exited with status 0 on SIGINT. The independent 1,500-row recovery exercise reproduced the exact probabilities and preserved the operator acknowledgement. All seven notebook code cells reran and reproduced the selected model, frozen threshold and all five confusion matrices. No P0, P1 or P2 defects remain open. [Test results](TEST_RESULTS.md)

## Repository and release files

The project has its own local Git repository. `main` integrates the eight phase branches and the independent QA branch. The `submission-v1` tag identifies the released code. The course materials remain outside the project repository. [Git and phase status](PROJECT_STATUS.md)

| Location | Contents |
| --- | --- |
| `predictive_maintenance.ipynb`, `submission/predictive_maintenance_executed.ipynb` | Source notebook and its verified executed copy. The archive includes the executed copy under the submission name. |
| `report.pdf` | Technical report on data, features, model selection, evaluation, streaming, and optimization. |
| `deployment/`, `requirements.txt`, `README.md` | Spark jobs, configuration, pinned environment, setup instructions and operator guide. |
| `visualizations/` | Dataset, model, threshold and performance figures, plus the dashboard. |
| `tests/`, `docs/`, `artifacts/` | Tests, phase documentation, and measured evidence. The release includes the selected model and policy. |
| `submission/predictive-maintenance.zip` | Complete submission archive with the executed notebook, report, deployment package, visualizations, selected model and QA evidence. |

The source CSV is acquired from Kaggle using the verified download and checksum in the README. The package excludes source data, account credentials and transient runtime state. The verified environment was local Jupyter on Apple Silicon. Hosted Colab and multi-host deployment were outside the executed QA environment. [Setup and reproduction](../README.md)
