# Independent QA report

The audit compared the project with the lecturer's brief and the master design. All nine mandatory gates passed. The final technical QA verdict is approved for submission based on the native Apple Silicon runtime, the full assigned dataset, the recorded experiments, and independent reruns from the extracted release candidate.

## Acceptance gates

| Gate | Status | Independent evidence |
| --- | --- | --- |
| 1. Environment and data | PASS | Checked ARM64 Python 3.11.14, Java 17.0.21.1, PySpark 4.0.2 and dependency compatibility. Independently verified the assigned CSV checksum and inspected the data dictionary and runtime evidence. Spark opened local and HDFS Parquet. Unique product and row IDs and absent event timestamps justify the same-row target. |
| 2. Data engineering | PASS | Reran the two ingestion and malformed-record regression tests. Compared every retained field of the 10,000 source rows with both persisted local and HDFS Parquet. All accepted rows matched and the source audit reconciles 10,000 accepted and zero quarantined records. |
| 3. Feature engineering | PASS | Confirmed the declared sensor allowlist and 7,000/1,500/1,500 disjoint split membership. Recomputed deterministic assignments after repartitioning and verified train-only fold labels. Reran feature parity with injected non-feature fields, formulas, unknown category and missing-value checks. |
| 4. Modeling | PASS | Checked ten development configurations across five families, model registry metadata, 30 complete training-fold AP values, and test scoring for all five frozen family representatives. Reloaded the selected Spark pipeline directly from the unpacked ZIP through the deployment CLI. |
| 5. Evaluation | PASS | Verified registry and policy hashes, validation-only threshold maximization under the stated false-positive budget, split isolation, candidate selection, and frozen thresholds. Independently recomputed holdout AP, ROC AUC, and confusion matrices from score Parquet. Reviewed the evaluation figures and the report against these values. |
| 6. Streaming | PASS | The extracted model and policy processed the full 1,500-row holdout on HDFS. The second replay added one duplicate after restarting the original checkpoint. All 1,500 probabilities matched batch exactly, 140 alerts were emitted, and the dashboard's HTTP acknowledgement survived replay. |
| 7. Benchmarking | PASS | Independently checked eight actual SQLite benchmark outputs for identical 96 event IDs, probabilities and decisions, median p50/p95 and sustained rate arithmetic, and executor task participation on both standalone workers. Verified six separate skew run summaries, output counts/checksums, and documented time cost of salting. |
| 8. Packaging | PASS | Checked all 13 dependency pins, the source and configuration, the five-page rendered PDF, figures, dashboard assets and archive CRC. Independently reran all seven notebook code cells in a fresh kernel from an extracted archive. The same model, threshold and all five test confusion matrices reproduced. Reloaded the model and exercised the corrected CLI on HDFS from the refreshed archive. |
| 9. Independent QA | PASS | All 12 original pytest cases and the added two-signal shutdown regression passed. Release integration, documented runbook checks and the independent assignment audit passed. No P0 or P1 defect remains. |

## Defect register

| ID | Severity | Status | Reproduction and disposition |
| --- | --- | --- | --- |
| QA-01 | P3 | Verified fixed | Streaming examples originally referenced a non-existent selected-model alias and alternate holdout file. The verified source is the test partition and the CLI now names the frozen bundle and policy. Extracted model loading and replay passed with those artifacts. |
| QA-02 | P2 | Verified fixed | Standalone demo worker capacity was below Spark's default executor heap. The launch configuration now sets compatible executor resources. The final HDFS benchmark recorded scoring query work on both executors. |
| QA-03 | P2 | Verified fixed | Initial archive scoring succeeded and SIGINT shutdown produced a reentrant Py4J traceback. The handler now defers shutdown to ordinary control flow. The refreshed extracted CLI scored 96 held-out rows, raised five alerts, and exited successfully after SIGINT without a traceback. The isolated regression exercised SIGINT and SIGTERM. |
| QA-04 | P3 | Verified fixed | An extracted package contains the split manifest under artifacts/splits. The corrected runbook uses runtime/demo-prep/splits, which is absent in the refreshed archive. The runbook preparation reproduced the original split manifest. |

No P0 or P1 defect was found in the tested implementation. True warning lead time cannot be measured from the assigned snapshots. The storage and distributed scoring evidence describes one physical host. Hosted Colab and multi-host deployment were outside the executed QA environment.
