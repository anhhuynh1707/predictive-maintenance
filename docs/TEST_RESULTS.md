# Independent test results

## Initial audit

| Check | Outcome |
| --- | --- |
| Python, Java, and PySpark versions | Python 3.11.14 on ARM64, Eclipse Temurin Java 17.0.21.1, and PySpark 4.0.2. |
| `python -m pip check` | No broken requirements found. |
| `python -m pytest -q -p no:cacheprovider tests/test_evaluation.py tests/test_streaming_store.py` | 7 passed. Matplotlib emitted dependency deprecation warnings. |
| Spark ingestion regression and feature verifier | Both ingestion tests passed. Recomputed split assignments for all 10,000 rows after repartitioning. Raw, engineered and scaled feature vectors passed leakage checks. |
| Git hygiene | No tracked source-data, runtime, credentials or artifact paths. Representative source-data, credentials, and runtime paths are ignored. |
| CSV against local and HDFS Parquet | PASS. All 10,000 rows and every retained field match in each location. Both copies have the expected types and the complete source membership. |
| CSV against the persisted split partitions | PASS. The three partitions are disjoint and together match every source event and its values. Train has 6,763 negative and 237 positive rows. Validation and test each have 1,449 negative and 51 positive rows. |
| Train-only folds | PASS. Folds 0 to 2 have 79 failures each and 2,255, 2,254 and 2,254 non-failures, respectively. Validation and test have no fold assignments. |

The assigned source checksum is `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`. The independent Spark audit did not use the ingestion summary or split manifest as its expected records. It derived expected values directly from the assigned CSV, checked every row of each Parquet dataset, and independently enforced contract types, unique IDs, class counts and train-only fold membership.

Use the following command from the project root with the pinned environment and the same data locations. The auditor writes a compact JSON result under `artifacts/verification`.

```bash
python tests/verify_assigned_data_qa.py \
  --raw 'data/raw/machine failure.csv' \
  --local artifacts/ingestion/local/clean \
  --hdfs hdfs://127.0.0.1:19000/project5/ingestion/assigned-v4/clean \
  --splits artifacts/splits \
  --output artifacts/verification/independent_assigned_data.json
```

Actual held-out inference, policy checks, dashboard verification, repeated performance measurements, notebook execution, and archive verification require the integrated release candidate.

## Integrated release audit

| Check | Actual result |
| --- | --- |
| Full regression suite | 12 passed. The 192 warnings came from Matplotlib's Pyparsing dependency. |
| Independent development and holdout score computation | Recomputed 30 fold AP values from actual OOF score Parquet and five AP, ROC AUC, and confusion-matrix sets from holdout score Parquet. Verified score membership against the reserved splits. |
| Frozen policy and stream sink cross-check | Registry and policy hashes, threshold arithmetic, model version and all 140 alert decisions matched the evaluation. |
| Benchmark invariance | All eight retained SQLite outputs contained the same 96 measured events and unchanged scores or alert decisions. Both Spark executors completed scoring work. Six separate skew run summaries had the same output row total and checksum. |
| Extracted CLI stream and replay | Opened the versioned model and threshold from the archive, published 96 actual held-out observations in four HDFS files, and recorded 96 predictions and five alerts. The initial candidate's SIGINT shutdown produced a gateway traceback. |
| Extracted full checkpoint and dashboard run | 750 inputs before restart and 751 afterwards. The original HDFS checkpoint retained the query identity. The sink had 1,500 unique rows and 140 alerts, with zero maximum score difference from batch. Dashboard HTML, snapshot and acknowledgement returned HTTP 200 and the acknowledgment was preserved after replaying its event. |
| Technical report | Inspected all five rendered pages. Tables and text agree with the evaluation, source audit, stream and benchmark evidence. Observed validation and holdout false-positive rates are distinguished. The inspected PDF matches the archived PDF byte-for-byte. |
| Submission archive and notebook | Refreshed ZIP CRC passed with the same frozen model, policy, PDF, figures and executed notebook. Independent nbconvert execution from unpacked source completed seven code cells. The selected model, threshold within 1e-10, and all five test confusion matrices reproduced. |

The release candidate was reviewed from an isolated extraction. It does not rely on raw data, credentials, stream checkpoints, or SQLite state inside the submission archive.

The refreshed archive independently passed the extracted HDFS CLI test. The packaged scorer emitted 96 predictions and five alerts from four files and exited with code 0 on SIGINT, with no traceback. The added unit regression exercised both SIGINT and SIGTERM. All 13 packaged dependency pins matched the installed versions, and pip reported no broken requirements. The compact release audit is in artifacts/verification/independent_release_audit.json.
