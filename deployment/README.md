# Deployment and operator runbook

## Before starting

Use the pinned project environment and configure the storage URI, frozen model bundle, input location, prediction and alert sink, and checkpoint. The driver and any workers should be able to read from shared storage. Keep checkpoint and sink state on persistent storage with enough capacity for the run. Record the Spark application ID, configured model version, threshold, storage URI, and deployment topology in the run evidence.

## Start and monitor

These commands use the frozen release artifacts. After extracting the archive, obtain the source CSV and run both preparation commands to recreate the held-out inputs under a new `runtime/demo-prep/` path. The archived split manifest remains available under `artifacts/splits/` as evidence.

```bash
export SPARK_LOCAL_IP=127.0.0.1
python -m deployment.ingest --source 'data/raw/machine failure.csv' --storage-uri runtime/demo-prep/data --artifacts-dir runtime/demo-prep/ingestion
python -m deployment.splitting --clean runtime/demo-prep/data/clean --output runtime/demo-prep/splits
```

Use a fresh demo directory for each new model and checkpoint. From the repository root, start scoring in the first terminal.

```bash
MODEL=artifacts/models/assigned-v4-gradient-boosted-trees-weighted
python -m deployment.stream --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" --threshold artifacts/evaluation/threshold.json --input runtime/demo/input --checkpoint runtime/demo/checkpoint --database runtime/demo/operator.sqlite
```

Publish 64 held-out records from the second terminal. Start the local dashboard from a third terminal and open [the operator inbox](http://127.0.0.1:8765).

```bash
python -m deployment.replay --source runtime/demo-prep/splits/test --manifest artifacts/models/assigned-v4-gradient-boosted-trees-weighted/manifest.json --input runtime/demo/input --limit 64 --rows-per-file 8 --interval-seconds 0.5
python -m deployment.monitoring --database runtime/demo/operator.sqlite
```

For HDFS, use the same HDFS input URI in both processes and use a separate HDFS checkpoint URI in the scorer. The SQLite database stays on the supervised driver. For Spark standalone use `--master spark://HOST:PORT` in the scorer; keep replay local when the scorer occupies the worker slots. Verify that fresh micro-batches appear in the operator view. Check input rate, processing rate, batch duration, delivery delay, and the latest alert status. The view reports simulated event time and processing time separately.

Inspect alerts by event ID and model version. Compare the score to the frozen threshold and inspect the relevant equipment or sensor record. Record an acknowledgement after triage. An acknowledgement tracks operator action and does not change the underlying risk score.

## Stop and recover

Stop the replay producer first. Let the active query commit its last batches, then stop the query cleanly. For recovery after a failure, restore the same model, threshold, checkpoint, source and sink configuration. Restart scoring, check progress, and send a uniquely identified test record. Compare persisted rows and alerts before and after recovery to confirm the query resumed without duplicate notifications.

If the checkpoint or sink state is unavailable, recover from the paired backups for that deployment. For an intentionally new scoring run, give it fresh input and checkpoint locations and preserve prior prediction and acknowledgement history. Keep the original run evidence for comparison.

## Change or roll back a model

Keep the model and its threshold together in an immutable versioned bundle. Validate new versions on labeled data and compare their monitoring behavior before promotion. When deploying a new version, stop prospectively at a recorded source boundary and start a version-specific run with distinct checkpoint and input state. Verify one known alert and one known non-alert. Roll back by restoring the previous model and threshold together, then resume using the coordinated configuration for that version and the documented input boundary.

Review data-quality and monitoring summaries after each shift during rollout. Investigate sustained increases in invalid or missing readings, an unseen product type, a score distribution shift, or a rise in alert rate relative to the validated reference and the team's triage capacity. Check source parsing, units, and sensor calibration first. Investigate any sustained backlog or deterioration in p95 delivery delay against the operator's agreed latency target. Keep these targets configurable for each real deployment.

When technicians confirm failures and inspections, attach the verified outcome and timestamp to the original event ID. Compare the current model's observed recall, false-positive rate, and coverage on those newly labeled records. If performance degrades or the operating conditions change, train a candidate with labeled data available up to the fitting cutoff. Reserve a later labeled slice for validation and one for holdout. Compare the candidate with the current model using the same examples and operating budget. Freeze the candidate threshold from validation, verify serving parity and restart, and promote only after the project owner reviews the new holdout results and alert capacity. Preserve the old version and inbox for rollback.

## Scope of the evidence

The final report records the actual storage read-back, deployed topology, replay results, and benchmark configuration. HDFS read-back and Spark worker execution are separate checks. A simulated event time can support a streaming demonstration, and delivery delay measures pipeline behavior. Genuine warning lead time requires observed failure times.
