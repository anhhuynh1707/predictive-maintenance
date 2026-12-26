# Streaming scoring and maintenance alerts

The Spark driver loads one saved `PipelineModel`, its typed input manifest, and a frozen alert threshold for the same model version. The replay source can read held-out Parquet rows and publishes complete newline-delimited JSON files to a watched `file:` or `hdfs:` directory. Spark uses an explicit schema and admits a configurable maximum number of files per micro-batch. Replay copies the stable event ID and sensor fields only. The assigned dataset has no real event timestamps, so the demo synthesizes UTC event times and reports servicing latency from the actual replay publication clock.

## Run independently of Jupyter

Use project-relative paths from the repository root. The first command can use either the local Spark master or a standalone Spark master URL. Point both commands at the same input directory. Set the `--source` path to the reserved held-out records in cleaned form. Substitute an `hdfs://` URI for shared input and checkpoint directories in the HDFS deployment.

```bash
python -m deployment.stream \
  --model artifacts/models/selected/pipeline \
  --manifest artifacts/models/selected/manifest.json \
  --threshold artifacts/models/selected/threshold.json \
  --input runtime/demo/input \
  --checkpoint runtime/demo/checkpoint \
  --database runtime/demo/alerts.sqlite
```

From a separate terminal, replay a bounded number of held-out records. Use a local Spark context for the publisher if the scoring stream already occupies the worker slots.

```bash
python -m deployment.replay \
  --source artifacts/holdout.parquet \
  --manifest artifacts/models/selected/manifest.json \
  --input runtime/demo/input --rows-per-file 8 --limit 48 --interval-seconds 0.5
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

```bash
python -m unittest discover -s tests -p 'test_streaming_store.py'
PYTHONPATH=. python tests/verify_synthetic_stream.py
```

The fixture builds a small Spark model using artificial readings, publishes files after starting the stream, compares batch and streaming probabilities, and recovers with the original checkpoint and database. It does not evaluate the assigned dataset or replace the final held-out demonstration.

On December 26, Spark 4.0.2 at `local[2]` passed the fixture with two initial files and a maximum batch/stream probability difference of `0.0`. Restart retained the query ID. A replayed alert stayed acknowledged and a new event was scored. The test ended with three predictions, two alerts, one open alert, and four completed Spark input batches. Three storage unit tests and an HTTP dashboard acknowledgement smoke test also passed on synthetic data.
