# Snapshot ingestion and data quality

The input was Kaggle version 4's labeled `machine failure.csv`, with SHA-256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`. The Spark job read a single UTF-8 CSV with the published 14-column header and checked the BOM before reading data. The source contains no event timestamps or recurring equipment identifiers. Ingestion keeps the measured sensor state and the declared same-row failure flag. The streaming replayer supplies a simulated event time separately. [Assigned dataset](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions)

## Cleaning rules

| Rule | Result |
| --- | --- |
| Parse each source line with an explicit field layout | Preserve malformed rows in quarantine with a source URI, byte offset, raw CSV and error code. Verify the header in order before processing records. |
| Require a positive integer UDI, nonempty product ID, and binary failure flag | Quarantine invalid rows. Build the stable event ID as `kaggle-v4:<UDI>`. Keep both source IDs for audit. |
| Normalize surrounding whitespace and parse numeric columns into the released schema | Carry blank readings forward as null for fold-local imputation. Quarantine snapshots with all five numeric readings missing, unparseable nonblank values, nonfinite values, negative readings, nonpositive kelvin values, or unexpected nonblank product types. |
| Validate units without trimming plausible extremes | Keep finite measurements that pass physical bounds and record the observed ranges. No clipping, smoothing, or outlier deletion was applied to the accepted source. |
| Reconcile repeated UDI | Retain the earliest byte offset for repeated canonical records. If distinct valid records share a UDI, quarantine every row in that conflicting group. |
| Audit five failure-mode flags | Compare the declared target against their logical OR. Preserve the declared label and exclude mode flags from clean Parquet and the model feature vector. |
| Preserve complete writes | Verify the clean and quarantine Parquet schemas and row counts in a shared staging directory, publish both by filesystem rename, then read them again at their final URIs. Use a fresh destination for another ingestion run. |

## Actual Spark results

The assigned CSV ran with PySpark 4.0.2 and `local[2]`. Local Parquet publication and read-back both succeeded.

| Check | Count |
| --- | ---: |
| Source data records | 10,000 |
| Accepted records | 10,000 |
| Quarantined records | 0 |
| Malformed CSV records | 0 |
| Exact repeats after the first record | 0 |
| Rows with conflicting UDI | 0 |
| Clean records labeled no failure | 9,661 |
| Clean records labeled failure | 339 |
| Positive mode and no-failure label | 18 |
| Failure label with no positive mode | 9 |

All source fields had zero blank values, and no accepted sensor value was null. Failure prevalence was **3.39%**. The 27 mode/target disagreements were retained with the original declared target.

| Product type | No failure | Failure |
| --- | ---: | ---: |
| H | 982 | 21 |
| L | 5,765 | 235 |
| M | 2,914 | 83 |

| Measurement | Minimum | Maximum |
| --- | ---: | ---: |
| Air temperature (K) | 295.3 | 304.5 |
| Process temperature (K) | 305.7 | 313.8 |
| Rotational speed (rpm) | 1,168 | 2,886 |
| Torque (Nm) | 3.8 | 76.6 |
| Tool wear (min) | 0 | 253 |

The local run read 10,000 clean rows and zero quarantine rows from `artifacts/ingestion/local`. A separate run wrote the entire assigned dataset to `hdfs://127.0.0.1:19000/project5/ingestion/assigned-v4` and read back the same counts from the final clean and quarantine directories. The generated data-quality figure is in `visualizations/data_quality.png` and the HDFS audit is in `artifacts/verification/assigned_hdfs_ingestion.json`.

## Reproduction

With the project Python environment activated, run the following against a new local destination.

```bash
python -m deployment.ingest \
  --source 'data/raw/machine failure.csv' \
  --storage-uri artifacts/ingestion/audit-run-1 \
  --artifacts-dir artifacts/ingestion/audit-run-1-report
```

To use HDFS, replace the storage path with a new `hdfs://` URI on the verified cluster. Analysts can call `deployment.storage.read_clean(spark, storage_uri)` to load the clean table. Keep the source and quarantine data outside the submission archive.
