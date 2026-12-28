# Streaming scoring and maintenance alerts

The Spark driver loads one saved `PipelineModel`, its typed input manifest, and a frozen alert threshold for the same model version. The replay source can read held-out Parquet rows and publishes complete newline-delimited JSON files to a watched `file:` or `hdfs:` directory. Spark uses an explicit schema and admits a configurable maximum number of files per micro-batch. Replay copies the stable event ID and sensor fields only. The assigned dataset has no real event timestamps, so the demo synthesizes UTC event times and reports servicing latency from the actual replay publication clock.

## Run independently of Jupyter

Run the preparation commands in the [operator runbook](../deployment/README.md) to recreate held-out inputs from the assigned CSV. Use the pinned Python environment and start HDFS as described in the [environment guide](environment_report.md). The commands below use the frozen model, separate HDFS paths for input and checkpoint, and a persistent local prediction database. Both scoring and replay must use the same input directory. For local development, replace the two HDFS paths with distinct local directories.

```bash
python -m deployment.stream \
  --model artifacts/models/assigned-v4-gradient-boosted-trees-weighted/pipeline \
  --manifest artifacts/models/assigned-v4-gradient-boosted-trees-weighted/manifest.json \
  --threshold artifacts/evaluation/threshold.json \
  --input hdfs://127.0.0.1:19000/predictive-maintenance/demo/input \
  --checkpoint hdfs://127.0.0.1:19000/predictive-maintenance/demo/checkpoint \
  --database runtime/demo/alerts.sqlite
```

After the scoring command prints its active query ID, replay a bounded number of held-out records from a separate terminal. Use new input, checkpoint, and database paths for a fresh demonstration. To target Spark Standalone, pass `--master` and the master URL to the scoring command. Keep the publisher on a local Spark context if the scoring stream already occupies the worker slots.

```bash
python -m deployment.replay \
  --source runtime/demo-prep/splits/test \
  --manifest artifacts/models/assigned-v4-gradient-boosted-trees-weighted/manifest.json \
  --input hdfs://127.0.0.1:19000/predictive-maintenance/demo/input \
  --rows-per-file 8 --limit 48 --interval-seconds 0.5
```

Open the dashboard at `http://127.0.0.1:8765` after starting the local operator service.

```bash
python -m deployment.monitoring --database runtime/demo/alerts.sqlite
```

## Reuse in the notebook and benchmark

- `load_scoring_bundle(spark, model_uri, manifest_path, threshold_path)` checks the model version and builds the same label-free schema used by the deployed reader.
- `start_stream(spark, bundle, input_uri, checkpoint_uri, store, trigger=..., max_files_per_trigger=...)` returns an active Spark query.
- `replay_records(heldout_dataframe, bundle.input_schema, input_uri, rows_per_file=..., interval_seconds=..., limit=..., on_publish=...)` publishes a deterministic event-ID-ordered replay and returns file and row counts with first and last file-visible times. The optional callback receives `(event_ids, visible_at)` after each atomic rename so the benchmark measures from the point the file becomes visible.
- `wait_for_count(query, store, expected_count, timeout_seconds=...)` bounds notebook waiting. Call `query.processAllAvailable()` and `capture_progress(query, store)` while the producer is stopped to include the last completed batch, then `query.stop()` in `finally`.
- `score_records` exposes event-ID-keyed batch probabilities for parity checks. Compare the saved-model batch and stream scores with an absolute tolerance of `1e-10`.

## Recovery and operator behavior

Each micro-batch writes predictions and alert statuses in one SQLite transaction on the supervised driver. The database records completed batches for retries. A unique `(event_id, model_version)` key also prevents duplicate notifications if the producer replayed an event into a new file. The dashboard inbox queries above-threshold results from this database, with `open` and `acknowledged` statuses. An operator can acknowledge an alert after initiating inspection. A retry leaves that acknowledgement unchanged.

Keep both the Spark checkpoint and the local database for restart. Start the stream again with identical model, threshold, source, checkpoint, and database arguments. To deploy a changed model or roll back, select the versioned model and policy together, start with a new source and checkpoint, and use a fresh replay. The database and dashboard are single-driver demonstration components. Executor-side scoring continues to run in Spark. Driver-side transactional writes can limit throughput and are included in the benchmark.

Each result carries an event timestamp, producer publication timestamp, processing timestamp, and sink commit timestamp. Publication time is recorded immediately before building and atomically renaming the small output file. The sink timestamp is recorded immediately before committing the SQLite transaction. Their difference includes the file publication, waiting for the next micro-batch, Spark scoring, and sink writes. It does not measure lead time before equipment failure. The dashboard reports p95 over its 80 most recent predictions. Spark query progress supplies input and processing rates and batch duration.

## Verification commands

### Assigned holdout on HDFS

Start the configured HDFS service and run from the project root with the same model, split, and frozen policy artifacts. The verifier opens its own dashboard server on a free local port. It requires a new HDFS run path and a new local runtime directory so earlier evidence stays intact.

```bash
run_id=$(date -u +%Y%m%dT%H%M%SZ)
PYTHONPATH=. python tests/verify_release_stream.py \
  --splits runtime/demo-prep/splits \
  --hdfs-run "hdfs://127.0.0.1:19000/predictive-maintenance/verification/holdout-$run_id" \
  --runtime "runtime/verification/holdout-$run_id" \
  --output "artifacts/verification/release_stream-$run_id.json"
```

The recorded verification in `artifacts/verification/release_stream.json` used Spark 4.0.2 and model `assigned-v4-gradient-boosted-trees-weighted` at threshold `0.6535234482646377`. The model version, threshold, and frozen policy checksum match the held-out evaluation. The first six files arrived after query startup and contained 750 rows. After restarting with the original HDFS checkpoint and local database, the query kept its identity and processed seven new files containing 751 rows, including one duplicate.

The sink contained 1,500 unique predictions after 1,501 inputs. All 1,500 batch and streaming probabilities matched exactly, within the `1e-10` acceptance tolerance. All 140 expected alerts appeared, matching the evaluation confusion matrix with 47 true positives and 93 false positives. A dashboard acknowledgement survived the duplicate replay, leaving 139 open alerts. The verifier exercised the dashboard page, data endpoint, and acknowledgement endpoint over HTTP.

### Synthetic fixture and sink tests

```bash
python -m unittest discover -s tests -p 'test_streaming_store.py'
PYTHONPATH=. python tests/verify_synthetic_stream.py
```

The fixture builds a small Spark model using artificial readings, publishes files after starting the stream, compares batch and streaming probabilities, and recovers with the original checkpoint and database. It does not evaluate the assigned dataset or replace the final held-out demonstration.

On December 26, Spark 4.0.2 at `local[2]` passed the fixture with two initial files and a maximum batch/stream probability difference of `0.0`. Restart retained the query ID. A replayed alert stayed acknowledged and a new event was scored. The test ended with three predictions, two alerts, one open alert, and four completed Spark input batches. Three storage unit tests and an HTTP dashboard acknowledgement smoke test also passed on synthetic data.
