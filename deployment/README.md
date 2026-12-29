# Deployment and operator runbook

## Before starting

Use the pinned project environment and configure the storage URI, frozen model bundle, input location, prediction and alert sink, and checkpoint. The driver and any workers should be able to read from shared storage. Keep checkpoint and sink state on persistent storage with enough capacity for the run. Record the Spark application ID, configured model version, threshold, storage URI, and deployment topology in the run evidence.

## Start and monitor

From a fresh clone, follow the root README to prepare the environment and obtain the verified CSV. Train and evaluate in a new directory for each run; the following commands work without pre-trained models or generated artifacts.

```bash
export SPARK_LOCAL_IP=127.0.0.1
RUN=runtime/demo-prep
python -m deployment.ingest --source 'data/raw/machine failure.csv' --storage-uri "$RUN/data" --artifacts-dir "$RUN/ingestion"
python -m deployment.splitting --clean "$RUN/data/clean" --output "$RUN/splits"
python -m deployment.train --split-root "$RUN/splits" --artifacts "$RUN" --run-id assigned-v4
python -m deployment.evaluate freeze-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json"
python -m deployment.evaluate test-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json" --split-root "$RUN/splits" --model-root "$RUN/models" --output "$RUN/evaluation/evaluation.json" --predictions "$RUN/evaluation/test_predictions" --figures "$RUN/figures"
```

In the first terminal, start the scorer using the model version selected during validation:

```bash
RUN=runtime/demo-prep
MODEL="$RUN/models/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$RUN/evaluation/threshold.json")"
python -m deployment.stream --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" --threshold "$RUN/evaluation/threshold.json" --input runtime/demo/input --checkpoint runtime/demo/checkpoint --database runtime/demo/operator.sqlite
```

Publish 64 held-out records from a second terminal with the project environment activated:

```bash
RUN=runtime/demo-prep
MODEL="$RUN/models/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$RUN/evaluation/threshold.json")"
python -m deployment.replay --source "$RUN/splits/test" --manifest "$MODEL/manifest.json" --input runtime/demo/input --limit 64 --rows-per-file 8 --interval-seconds 0.5
```

Start the dashboard from a third terminal and open [the operator inbox](http://127.0.0.1:8765).

```bash
python -m deployment.monitoring --database runtime/demo/operator.sqlite
```

Use a fresh input, checkpoint, and database directory for each new deployment.

For HDFS, use the same HDFS input URI in both processes and use a separate HDFS checkpoint URI in the scorer. The SQLite database stays on the supervised driver. For Spark standalone use `--master spark://HOST:PORT` in the scorer; keep replay local when the scorer occupies the worker slots. Verify that fresh micro-batches appear in the operator view. Check input rate, processing rate, batch duration, recent p95 delivery latency, and alert status.

### Reading the operator dashboard

- **Failure score** (stored as `probability`): a bounded model score from 0 to 1 for the sensor snapshot’s same-row failure label. It is not a calibrated probability of a future failure.
- **Alert cutoff** (stored as `threshold`): the frozen, validation-selected threshold for that model version. An alert is opened when the failure score is greater than or equal to the cutoff, using full precision. The chart legend shows the most recent model's cutoff and the table shows each alert's cutoff; displayed values are rounded to six decimal places (full values are available on hover).
- **Replay event time** (stored as `event_time`): simulated in UTC; in the assigned dataset replay, this defaults to the producer timestamp when no source event time is present. It is not an actual recorded sensor timestamp. **Processed at** is the scorer's per-event write timestamp in UTC; the chart is ordered by this processing time.
- **Detection latency**: the time from replay publication to per-event detection/processing. **Recent p95 delivery latency** is the dashboard's end-to-end metric, specifically the 95th-percentile elapsed time from the producer's payload publication timestamp to the SQLite batch commit marker, across up to the latest 80 predictions. The payload timestamp precedes file publication completion; the commit marker is written immediately before transaction commit.
- **Warning lead time**: how long an actionable alert precedes a verified physical failure. The assigned snapshot dataset has no actual failure or sensor times, so no warning lead time can be measured.

Inspect alerts by event ID and model version. Compare each failure score to its alert cutoff and review the sensor record. Record an acknowledgement after triage. An acknowledgement records operator action without changing the failure score.

## Stop and recover

Stop the replay producer first. Let the active query commit its last batches, then stop the query cleanly. For recovery after a failure, restore the same model, threshold, checkpoint, source and sink configuration. Restart scoring, check progress, and send a uniquely identified test record. Compare persisted rows and alerts before and after recovery to confirm the query resumed without duplicate notifications.

If the checkpoint or sink state is unavailable, recover from the paired backups for that deployment. For an intentionally new scoring run, give it fresh input and checkpoint locations and preserve prior prediction and acknowledgement history. Keep the original run evidence for comparison.

## Change or roll back a model

Keep the model and its threshold together in an immutable versioned bundle. Validate new versions on labeled data and compare their monitoring behavior before promotion. When deploying a new version, stop prospectively at a recorded source boundary and start a version-specific run with distinct checkpoint and input state. Verify one known alert and one known non-alert. Roll back by restoring the previous model and threshold together, then resume using the coordinated configuration for that version and the documented input boundary.

Review data-quality and monitoring summaries after each shift during rollout. Investigate sustained increases in invalid or missing readings, an unseen product type, a score distribution shift, or a rise in alert rate relative to the validated reference and the team's triage capacity. Check source parsing, units, and sensor calibration first. Investigate any sustained backlog or deterioration in p95 delivery delay against the operator's agreed latency target. Keep these targets configurable for each real deployment.

When technicians confirm failures and inspections, attach the verified outcome and timestamp to the original event ID. Compare the current model's observed recall, false-positive rate, and coverage on those newly labeled records. If performance degrades or the operating conditions change, train a candidate with labeled data available up to the fitting cutoff. Reserve a later labeled slice for validation and one for holdout. Compare the candidate with the current model using the same examples and operating budget. Freeze the candidate threshold from validation, verify serving parity and restart, and promote only after the project owner reviews the new holdout results and alert capacity. Preserve the old version and inbox for rollback.

## Distributed storage and Spark

For a local HDFS demonstration, install Java 17, Maven, and download/unpack Apache Hadoop 3.5.0. From the project root:

```bash
python -m deployment.hdfs install --hadoop-home /path/to/unpacked/hadoop-3.5.0
python -m deployment.hdfs start
python -m deployment.hdfs status
python -m deployment.smoke_test --storage hdfs://127.0.0.1:19000/predictive-maintenance
```

Set `PREDICTIVE_MAINTENANCE_STORAGE_URI=hdfs://127.0.0.1:19000/predictive-maintenance` before launching JupyterLab to exercise HDFS ingestion and replay. To demonstrate worker participation, use the standalone launcher:

```bash
python -m deployment.standalone --workers 2 --logs runtime/standalone -- python -m deployment.cluster_probe --uri hdfs://127.0.0.1:19000/predictive-maintenance/probe --expected-executors 2 --output runtime/cluster_probe.json
python -m deployment.hdfs stop
```

## Performance benchmarks

After training, compare the baseline and tuned replay and measure the separate skew experiment:

```bash
RUN=runtime/demo-prep
MODEL="$RUN/models/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$RUN/evaluation/threshold.json")"
python -m deployment.benchmark --source "$RUN/splits/test" --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" --threshold "$RUN/evaluation/threshold.json" --storage-root "$RUN/benchmark-replay" --output-dir "$RUN/benchmarks" --figure "$RUN/figures/performance_comparison.png"
python -m deployment.optimization --output "$RUN/benchmarks/skew.json"
```

HDFS read-back and Spark worker execution are separate checks. Replay event time is simulated for this dataset; delivery latency measures software pipeline behavior. Genuine warning lead time requires observed sensor and physical failure times.
