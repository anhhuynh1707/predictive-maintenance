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
