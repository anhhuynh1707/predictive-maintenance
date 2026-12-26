# Deployment and operator runbook

## Before starting

Use the pinned project environment and configure the storage URI, frozen model bundle, input location, prediction and alert sink, and checkpoint. The driver and any workers should be able to read from shared storage. Keep checkpoint and sink state on persistent storage with enough capacity for the run. Record the Spark application ID, configured model version, threshold, storage URI, and deployment topology in the run evidence.

## Start and monitor

Start the scoring query before launching the bounded replay or other producer. The producer writes complete files at a controlled rate. Verify that fresh micro-batches appear in the query progress log and that the first accepted prediction arrives in the operator view. Check input rate, processing rate, batch duration, delivery delay, and the latest alert status. The view reports event and processing times separately. Replay event timestamps are simulated when the source CSV has no timestamps.

Inspect alerts by event ID and model version. Compare the score to the frozen threshold and inspect the relevant equipment or sensor record. Record an acknowledgement after triage. An acknowledgement tracks operator action and does not change the underlying risk score.

## Stop and recover

Stop the replay producer first. Let the active query commit its last batches, then stop the query cleanly. For recovery after a failure, restore the same model, threshold, checkpoint, source and sink configuration. Restart scoring, check progress, and send a uniquely identified test record. Compare persisted rows and alerts before and after recovery to confirm the query resumed without duplicate notifications.

If the checkpoint or sink state is unavailable, recover from the paired backups for that deployment. For an intentionally new scoring run, give it fresh input and checkpoint locations and preserve prior prediction and acknowledgement history. Keep the original run evidence for comparison.

## Change or roll back a model

Keep the model and its threshold together in an immutable versioned bundle. Validate new versions on labeled data and compare their monitoring behavior before promotion. When deploying a new version, stop prospectively at a recorded source boundary and start a version-specific run with distinct checkpoint and input state. Verify one known alert and one known non-alert. Roll back by restoring the previous model and threshold together, then resume using the coordinated configuration for that version and the documented input boundary.

## Scope of the evidence

The final report records the actual storage read-back, deployed topology, replay results, and benchmark configuration. HDFS read-back and Spark worker execution are separate checks. A simulated event time can support a streaming demonstration, and delivery delay measures pipeline behavior. Genuine warning lead time requires observed failure times.
