"""Compare uninterrupted scoring with a controlled query restart during sustained replay.

The driver and producer stay alive. This is a graceful query stop/restart exercise,
not a driver crash, abrupt kill, or distributed exactly-once proof.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import subprocess
from threading import Lock
import time
import traceback

from deployment.alerts import AlertStore, utc_now
from deployment.benchmark import batch_metrics, replay_metrics, seconds, wait_for_progress
from deployment.environment import runtime_setting
from deployment.evaluate import load_frozen_policy
from deployment.optimization import executor_tasks
from deployment.parquet_rows import read_local_parquet_rows
from deployment.platform_utils import spark_path, spark_child_uri
from deployment.replay import SparkFileLocation, replay_records
from deployment.stream import (
    capture_progress, load_scoring_bundle, score_records, spark_session, start_stream,
    wait_for_count,
)
from deployment.workload import DATASET_SHA256

TOLERANCE = 1e-10
RELEASE_MODEL = "assigned-v4-gradient-boosted-trees-weighted"
RELEASE_THRESHOLD = 0.6535234482646377
RELEASE_CANDIDATE = "gradient-boosted-trees-weighted"
# Canonical digest of sorted [event_id, label, IEEE-754 score.hex()] triples
# from the audited original test_predictions Parquet. Independent of partition,
# row order, filename, compression, and Parquet writer metadata.
RELEASE_HOLDOUT_SCORE_SHA256 = "4f0d09779cb0c3b45f86bc309312c53a2573523a448c79d1894e582a54c86819"
RELEASE_TRAIN_ROWS, RELEASE_VALIDATION_ROWS, RELEASE_HOLDOUT_ROWS = 7000, 1500, 1500
SENSOR_COLUMNS = {
    "product_type": ("Type", str),
    "air_temperature_k": ("Air temperature [K]", float),
    "process_temperature_k": ("Process temperature [K]", float),
    "rotational_speed_rpm": ("Rotational speed [rpm]", int),
    "torque_nm": ("Torque [Nm]", float),
    "tool_wear_min": ("Tool wear [min]", int),
}


def read_verified_raw_rows(path):
    """Pin the assigned raw CSV and derive independent ID, label and sensor values."""
    if sha256(Path(path).read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Raw CSV SHA-256 differs from the verified assigned version")
    raw = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            event_id = f"kaggle-v4:{int(row['UDI'])}"
            label = int(row["Machine failure"])
            if event_id in raw or label not in (0, 1):
                raise ValueError(f"Duplicate or invalid raw event: {event_id}")
            raw[event_id] = {
                "event_id": event_id, "label": label,
                **{name: convert(row[field]) for name, (field, convert) in SENSOR_COLUMNS.items()},
            }
    return raw


def reference_score_digest(rows):
    """Canonical semantic digest, retaining all binary64 score bits."""
    canonical = sorted((row["event_id"], int(row["label"]), float(row["probability"]).hex())
                       for row in rows)
    return sha256(json.dumps(canonical, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def verify_release_reference(raw, policy, reference_rows):
    """Reconcile authentic archived weighted-GBT scores to raw and policy complement."""
    if (policy["model_version"] != RELEASE_MODEL or policy["threshold"] != RELEASE_THRESHOLD
            or policy["candidate_id"] != RELEASE_CANDIDATE):
        raise ValueError("T6 must use the historical released candidate, model and alert cutoff")
    train = policy["development_event_ids"]["train"]
    validation = policy["development_event_ids"]["validation"]
    train_ids, validation_ids = set(train), set(validation)
    if (len(train) != RELEASE_TRAIN_ROWS or len(validation) != RELEASE_VALIDATION_ROWS
            or len(train_ids) != len(train) or len(validation_ids) != len(validation)
            or train_ids & validation_ids
            or not (train_ids | validation_ids) <= raw.keys()):
        raise ValueError("Invalid development ID membership for the historical release")
    heldout = raw.keys() - (train_ids | validation_ids)
    if len(heldout) != RELEASE_HOLDOUT_ROWS:
        raise ValueError("Historical policy complement must contain exactly the released holdout size")
    selected = [row for row in reference_rows if row["candidate_id"] == RELEASE_CANDIDATE]
    reference = by_event(selected)
    if reference.keys() != heldout:
        raise ValueError("Historical score reference IDs differ from the verified policy complement")
    for event_id, row in reference.items():
        if row["label"] != raw[event_id]["label"]:
            raise ValueError(f"Historical score reference label differs from raw CSV: {event_id}")
        score = row["probability"]
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid historical reference score: {event_id}")
    digest = reference_score_digest(selected)
    if digest != RELEASE_HOLDOUT_SCORE_SHA256:
        raise ValueError("Historical score reference digest differs from the audited original release; "
                         "a regenerated reference must have identical stored scores and labels")
    return {event_id: row["probability"] for event_id, row in reference.items()}


def verify_source_rows(rows, raw, reference):
    """Require the complete historical holdout and exact original model inputs."""
    actual = by_event(rows)
    if actual.keys() != reference.keys():
        raise ValueError("Replay source IDs differ from the verified historical holdout")
    for event_id, row in actual.items():
        expected = raw[event_id]
        for field in ("label", *SENSOR_COLUMNS):
            value = row.get(field)
            if (value != expected[field] or isinstance(value, bool)
                    or (isinstance(expected[field], (int, float))
                        and (not isinstance(value, (int, float)) or not math.isfinite(value)))):
                raise ValueError(f"Replay source field {field} differs from verified raw CSV: {event_id}")
    return len(actual)


def verify_batch_scores(rows, reference, threshold):
    """Require actual loaded model scores/decisions to match independent frozen scores."""
    actual = by_event(rows)
    if actual.keys() != reference.keys():
        raise ValueError("Batch score IDs differ from the complete historical holdout")
    max_delta = 0.0
    for event_id, row in actual.items():
        observed, expected = row["probability"], reference[event_id]
        if (not isinstance(observed, (int, float)) or not math.isfinite(observed)
                or not 0 <= observed <= 1
                or not math.isclose(observed, expected, rel_tol=0, abs_tol=TOLERANCE)):
            raise ValueError(f"Loaded model historical score parity failed: {event_id}")
        if (observed >= threshold) != (expected >= threshold):
            raise ValueError(f"Loaded model historical alert decision parity failed: {event_id}")
        max_delta = max(max_delta, abs(observed - expected))
    return max_delta


def verify_reference_inputs(args):
    policy, policy_hash = load_frozen_policy(args.threshold)
    raw = read_verified_raw_rows(args.raw)
    reference = verify_release_reference(raw, policy, read_local_parquet_rows(args.reference))
    evidence = {
        "dataset_sha256": DATASET_SHA256, "policy_sha256": policy_hash,
        "reference": str(args.reference), "reference_candidate_sha256": RELEASE_HOLDOUT_SCORE_SHA256,
        "reference_candidate": RELEASE_CANDIDATE, "reference_rows": len(reference),
        "source": args.source, "historical_membership_verified": True,
    }
    return policy, policy_hash, raw, reference, evidence


def by_event(rows):
    result = {}
    for row in rows:
        event_id = row["event_id"]
        if not event_id or event_id in result:
            raise ValueError(f"Duplicate or empty durable event ID: {event_id!r}")
        result[event_id] = row
    return result


def reconcile_predictions(reference, rows, model_version, threshold, *, acknowledged=None):
    """Independently reconcile IDs, model/cutoff, scores, alert flags and optional ack."""
    if not reference:
        raise ValueError("The reference must not be empty")
    actual = by_event(rows)
    missing = reference.keys() - actual.keys()
    unexpected = actual.keys() - reference.keys()
    if missing or unexpected:
        raise ValueError(f"Durable event reconciliation failed: {len(missing)} missing, "
                         f"{len(unexpected)} unexpected")
    delta = 0.0
    for event_id, expected in reference.items():
        row = actual[event_id]
        score = row["probability"]
        if not (math.isfinite(score) and 0 <= score <= 1 and math.isfinite(expected)
                and 0 <= expected <= 1):
            raise ValueError(f"Invalid failure score for {event_id}")
        delta = max(delta, abs(score - expected))
        if not math.isclose(score, expected, rel_tol=0, abs_tol=TOLERANCE):
            raise ValueError(f"Failure score parity failed for {event_id}")
        if row["model_version"] != model_version or row["threshold"] != threshold:
            raise ValueError(f"Model/policy mismatch for {event_id}")
        expected_alert = expected >= threshold
        actual_alert = row["alert_status"] in ("open", "acknowledged")
        if (row["alert_status"] not in (None, "open", "acknowledged")
                or actual_alert != expected_alert or actual_alert != (score >= threshold)):
            raise ValueError(f"Alert decision parity failed for {event_id}")
        if not row["event_time"] or not row["published_at"] or not row["committed_at"]:
            raise ValueError(f"Missing timestamp for {event_id}")
    if acknowledged is not None:
        event_id, acknowledged_at = acknowledged
        row = actual[event_id]
        if (not acknowledged_at or row["alert_status"] != "acknowledged"
                or row["acknowledged_at"] != acknowledged_at):
            raise ValueError("Pre-restart acknowledgement was not preserved")
    return {
        "expected_rows": len(reference), "persisted_unique_rows": len(actual),
        "missing": 0, "unexpected": 0, "duplicates": 0,
        "all_scores_and_alert_flags_match": True, "max_absolute_score_delta": delta,
        "score_tolerance": TOLERANCE, "alert_count": sum(s >= threshold for s in reference.values()),
        "acknowledgement_preserved": acknowledged is not None,
    }


def verify_committed_rows(before, after):
    """Check already durable rows have not been replaced or lost by recovery."""
    final = by_event(after)
    for event_id, row in by_event(before).items():
        if event_id not in final or final[event_id] != row:
            raise ValueError(f"Previously committed row changed or disappeared: {event_id}")
    return len(before)


class Publications:
    """Thread-safe immutable snapshots of atomic input file visibility evidence."""

    def __init__(self):
        self.lock = Lock()
        self.entries = []

    def record(self, ids, visible_at):
        with self.lock:
            self.entries.append((tuple(ids), visible_at))

    def snapshot(self):
        with self.lock:
            return list(self.entries)

    def count(self):
        return sum(len(ids) for ids, _ in self.snapshot())


def publications_between(entries, start, end):
    """Count files whose observed post-rename timestamp lies in the closed outage."""
    start_ts, end_ts = seconds(start), seconds(end)
    return [(ids, visible_at) for ids, visible_at in entries if start_ts < seconds(visible_at) < end_ts]


def executor_evidence(spark):
    """Preserve actual observed executor data; never infer counts from configuration."""
    try:
        observed = executor_tasks(spark)
    except Exception as exc:
        return {"observed": False, "reason": str(exc), "compute_executor_count": None}
    # Local[*] executes tasks on driver; a standalone driver is not a worker.
    local = spark.sparkContext.master.startswith("local") and not spark.sparkContext.master.startswith("local-cluster")
    compute = [identifier for identifier in observed if local or identifier != "driver"]
    return {"observed": True, "executors": observed, "compute_executor_count": len(compute),
            "local_driver_executes_tasks": local}


def require_remaining(deadline):
    seconds_left = deadline - time.monotonic()
    if seconds_left <= 0:
        raise TimeoutError("Recovery arm exceeded its time limit")
    return seconds_left


def query_active(query):
    if not query.isActive:
        raise RuntimeError(f"Scoring query stopped unexpectedly: {query.exception()}")


def row_for_event(store, event_id):
    return next((row for row in store.predictions() if row["event_id"] == event_id), None)


def run_arm(spark, bundle, measured, reference, alert_id, args, storage_root, name, *, restart):
    arm_uri = spark_child_uri(storage_root, name)
    input_uri = spark_child_uri(arm_uri, "input")
    checkpoint = spark_child_uri(arm_uri, "checkpoint")
    database = args.output / name / "predictions.sqlite"
    store = AlertStore(database)
    query_session = spark.newSession()
    query_session.conf.set("spark.sql.streaming.numRecentProgressUpdates", str(max(100, args.records * 2)))

    def start():
        return start_stream(query_session, bundle, input_uri, checkpoint, store,
                            trigger=args.trigger, max_files_per_trigger=args.max_files_per_trigger)

    publications = Publications()
    query = start()
    start_executors = executor_evidence(spark)
    query_id, run_ids = str(query.id), [str(query.runId)]
    deadline = time.monotonic() + args.timeout_seconds
    outage = None
    before = []
    future = None
    ack = None
    # Same uninterrupted producer function, same ordered cohort and cadence in both arms.
    # It is launched once and never paused, replaced or restarted.
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            future = executor.submit(
                replay_records, measured, bundle.input_schema, input_uri,
                rows_per_file=args.rows_per_file, interval_seconds=args.interval_seconds,
                on_publish=publications.record,
            )
            while True:
                require_remaining(deadline)
                if future.done():
                    # Surface actual producer failure before generic gate diagnostics.
                    future.result()
                    if restart:
                        raise RuntimeError("Replay finished before restart gate; use more rows or a slower cadence")
                query_active(query)
                capture_progress(query, store)
                completed = store.progress()
                alert_row = row_for_event(store, alert_id)
                if len(completed) >= args.restart_after_batches and alert_row:
                    if not store.acknowledge(alert_id, bundle.model_version):
                        raise RuntimeError("Acknowledging the committed alert failed")
                    ack = (alert_id, row_for_event(store, alert_id)["acknowledged_at"])
                    if not ack[1]:
                        raise RuntimeError("Acknowledgement timestamp missing")
                    break
                time.sleep(0.2)

            if restart:
                before = store.predictions()
                started_stop = time.monotonic()
                stop_requested_at = utc_now()
                rows_at_request = publications.count()
                if rows_at_request >= len(reference):
                    raise RuntimeError("Input fully published before restart; increase replay duration")
                query.stop()  # Controlled query stop, not driver/process termination.
                stopped_at = utc_now()
                stopped_monotonic = time.monotonic()
                capture_progress(query, store)
                # A batch may have committed while stop was requested. Capture all durable
                # rows when the query is stopped, so any such work is checked too.
                before = store.predictions()
                while True:
                    require_remaining(deadline)
                    now = utc_now()
                    during_outage = publications_between(publications.snapshot(), stopped_at, now)
                    if during_outage and time.monotonic() - stopped_monotonic >= args.outage_seconds:
                        break
                    if future.done():
                        future.result()
                        raise RuntimeError("Producer ended before publishing during the stopped query interval")
                    time.sleep(0.1)
                if publications.count() >= len(reference):
                    raise RuntimeError("Producer ended during the outage; use more rows/slower cadence")
                restart_requested_at = utc_now()
                before_restart_rows = publications.count()
                query = start()  # Same checkpoint, model and SQLite database.
                restarted_at = utc_now()
                active_monotonic = time.monotonic()
                if str(query.id) != query_id or str(query.runId) == run_ids[0]:
                    raise RuntimeError("Checkpoint query identity or new execution run identity was not preserved")
                query_active(query)
                run_ids.append(str(query.runId))
                outage = {
                    "kind": "controlled graceful query stop and restart; driver and producer remain alive",
                    "stop_requested_at": stop_requested_at, "query_fully_stopped_at": stopped_at,
                    "restart_requested_at": restart_requested_at, "query_restarted_at": restarted_at,
                    "stop_to_active_seconds": active_monotonic - started_stop,
                    "fully_stopped_to_active_seconds": active_monotonic - stopped_monotonic,
                    "published_rows_before_stop_request": rows_at_request,
                    "published_rows_before_restart_request": before_restart_rows,
                    "committed_rows_when_stopped": len(before),
                    "committed_batches_before_stop": len(completed),
                }

            while not future.done():
                require_remaining(deadline)
                query_active(query)
                capture_progress(query, store)
                time.sleep(0.2)
            replay = future.result()
            if replay.rows != len(reference):
                raise ValueError(f"Producer published {replay.rows} rows; expected {len(reference)}")
            wait_for_count(query, store, len(reference),
                           timeout_seconds=require_remaining(deadline))
            # Wait for measured sink-batch progress rather than treating a count alone as completion.
            rows = store.predictions()
            batches = wait_for_progress(query, store, {row["batch_id"] for row in rows})
            query_active(query)
            result = reconcile_predictions(reference, rows, bundle.model_version, bundle.threshold,
                                           acknowledged=ack)
            all_publications = publications.snapshot()
            metrics = replay_metrics(all_publications, rows)
            progress = batch_metrics(batches)
            if (metrics["backlog_after_final_commit_rows"] != 0
                    or progress["spark_reported_input_rows"] != len(reference)):
                raise ValueError("Backlog or Spark input count did not reconcile")
            if restart:
                during = publications_between(all_publications, outage["query_fully_stopped_at"],
                                              outage["restart_requested_at"])
                after = sum(len(ids) for ids, published_at in all_publications
                            if seconds(published_at) > seconds(outage["query_restarted_at"]))
                if not during or after == 0:
                    raise ValueError("Expected actual publications while fully stopped and after query resumed; "
                                     "use more rows or a slower cadence")
                committed_before = set(by_event(before))
                # The first newly durable event is a separate indicator from query activation.
                resumed_commits = [seconds(row["committed_at"]) for row in rows
                                   if row["event_id"] not in committed_before]
                if not resumed_commits:
                    raise ValueError("No additional durable commit after restart")
                first_new_commit = min(resumed_commits)
                if first_new_commit < seconds(outage["restart_requested_at"]):
                    raise ValueError("A post-restart commit preceded restart request")
                outage.update({
                    "restart_request_to_first_new_commit_seconds": (
                        first_new_commit - seconds(outage["restart_requested_at"])
                    ),
                    "restart_request_to_final_commit_seconds": (
                        max(seconds(row["committed_at"]) for row in rows)
                        - seconds(outage["restart_requested_at"])
                    ),
                    "files_published_while_fully_stopped": len(during),
                    "rows_published_while_fully_stopped": sum(len(ids) for ids, _ in during),
                    "rows_published_after_query_restarted": after,
                    "previously_committed_rows_unchanged": verify_committed_rows(before, rows),
                    "same_query_id_new_run_id": True,
                })
            (database.parent / "publications.json").write_text(
                json.dumps([{"event_ids": ids, "visible_at": at} for ids, at in all_publications], indent=2) + "\n"
            )
            (database.parent / "query_progress.json").write_text(json.dumps(batches, indent=2) + "\n")
            return {
                "arm": name, "database": str(database.resolve()), "input_uri": input_uri,
                "checkpoint_uri": checkpoint, "spark_application_id": spark.sparkContext.applicationId,
                "query_id": query_id, "query_run_ids": run_ids, "executor_start": start_executors,
                "executor_end": executor_evidence(spark), "reconciliation": result,
                "metrics": metrics, "query_progress": progress, "restart": outage,
                "acknowledgement": {"event_id": ack[0], "acknowledged_at": ack[1]},
            }, rows
        finally:
            if query.isActive:
                query.stop()
            capture_progress(query, store)


def experiment(args):
    # Check the exact historical decision contract before any Spark execution.
    policy, policy_hash, raw, historical_scores, provenance = verify_reference_inputs(args)
    if args.verify_inputs_only:
        verified = verify_source_rows(read_local_parquet_rows(args.source), raw, historical_scores)
        return {"status": "inputs_verified_model_not_run", **provenance, "source_rows_verified": verified}
    manifest_hash = sha256(args.manifest.read_bytes()).hexdigest()
    spark = spark_session("Predictive Maintenance recovery experiment", args.master, shuffle_partitions=4)
    measured = source_rows = None
    try:
        spark.sparkContext.setLogLevel("WARN")
        storage_root = SparkFileLocation(spark, args.storage_root or args.output / "storage")
        if storage_root.filesystem.exists(storage_root.path):
            raise FileExistsError("Choose a fresh storage root, including a fresh HDFS path")
        bundle = load_scoring_bundle(spark, args.model, args.manifest, args.threshold)
        if set(bundle.input_schema.fieldNames()) != set(SENSOR_COLUMNS):
            raise ValueError("Model input fields differ from the released sensor contract")
        source_rows = spark.read.parquet(spark_path(args.source)).select("event_id", "label", *SENSOR_COLUMNS).cache()
        verified = verify_source_rows([row.asDict() for row in source_rows.collect()], raw, historical_scores)
        # Labels are used only for provenance reconciliation; never pass them to model/replay.
        label_free = source_rows.select("event_id", *bundle.input_schema.fieldNames())
        full_batch = [row.asDict() for row in score_records(label_free, bundle).collect()]
        historical_delta = verify_batch_scores(full_batch, historical_scores, policy["threshold"])
        # Stream only the deterministic replay cohort after verifying the complete holdout.
        measured = label_free.orderBy("event_id").limit(args.records).cache()
        if measured.count() != args.records:
            raise ValueError("Insufficient historical replay rows")
        # Score frozen model once; keep development labels and failure flags out of the replay.
        batch = score_records(measured, bundle).collect()
        reference = {row.event_id: row.probability for row in batch}
        if len(reference) != args.records:
            raise ValueError("Expected unique held-out IDs")
        selected_reference = {event_id: historical_scores[event_id]
                              for event_id in sorted(historical_scores)[:args.records]}
        replay_batch_delta = verify_batch_scores([row.asDict() for row in batch], selected_reference,
                                                  policy["threshold"])
        alert_id = next((event_id for event_id in sorted(reference)
                         if reference[event_id] >= bundle.threshold), None)
        if alert_id is None:
            raise ValueError("Choose enough held-out rows to include at least one alert")
        arms = []
        results = []
        for name, restart in (("uninterrupted", False), ("restart", True)):
            result, rows = run_arm(spark, bundle, measured, reference, alert_id,
                                   args, storage_root.uri, name, restart=restart)
            arms.append(result)
            results.append(rows)
            (args.output / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        # Pairwise equality is separate from the independent batch reference.
        left, right = map(by_event, results)
        delta = max(abs(left[event]["probability"] - right[event]["probability"]) for event in left)
        if (delta > TOLERANCE or any((left[event]["alert_status"] is not None)
                                     != (right[event]["alert_status"] is not None) for event in left)):
            raise ValueError("The two stream arms differ")
        if (load_frozen_policy(args.threshold)[1] != policy_hash
                or sha256(args.manifest.read_bytes()).hexdigest() != manifest_hash):
            raise ValueError("Frozen alert policy or model manifest changed during the experiment")
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=False)
        return {
            "status": "completed", "experiment_id": args.output.name,
            "git_commit": revision.stdout.strip() if revision.returncode == 0 else None,
            "model_version": bundle.model_version, "threshold": bundle.threshold,
            "policy_sha256": policy_hash, "manifest_sha256": manifest_hash,
            "historical_provenance": {
                **provenance, "source_rows_verified": verified,
                "loaded_model_holdout_scores_verified": len(full_batch),
                "loaded_model_holdout_max_absolute_score_delta": historical_delta,
                "loaded_model_replay_max_absolute_score_delta": replay_batch_delta,
                "score_tolerance": TOLERANCE,
                "scope": "exact reference digest and raw inputs; loaded model score/alert equivalence "
                         "on the complete historical holdout, not byte-level model identity",
            },
            "model_uri": bundle.model_uri, "source": args.source, "spark_version": spark.version,
            "master": spark.sparkContext.master, "platform": platform.platform(),
            "storage_root": storage_root.uri,
            "source_id_sha256": sha256("\n".join(sorted(reference)).encode()).hexdigest(),
            "records": len(reference), "rows_per_file": args.rows_per_file,
            "interval_seconds": args.interval_seconds, "trigger": args.trigger,
            "max_files_per_trigger": args.max_files_per_trigger,
            "restart_after_batches": args.restart_after_batches, "minimum_outage_seconds": args.outage_seconds,
            "pairwise_max_score_delta": delta, "pairwise_alert_decisions_match": True,
            "latency_definition": "atomic file visibility (post-rename) to SQLite pre-commit marker, not warning lead time",
            "guarantee_scope": "single controlled query restart with retained checkpoint, same driver-local SQLite sink "
                               "and unchanged model/policy; no claim of abrupt process-loss recovery, checkpoint loss, "
                               "multi-driver sink safety or global exactly-once semantics",
            "arms": arms,
        }
    finally:
        if measured is not None:
            measured.unpersist()
        if source_rows is not None:
            source_rows.unpersist()
        spark.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="artifacts/splits/test")
    parser.add_argument("--model", default=f"artifacts/models/{RELEASE_MODEL}/pipeline")
    parser.add_argument("--manifest", type=Path, default=Path(f"artifacts/models/{RELEASE_MODEL}/manifest.json"))
    parser.add_argument("--threshold", type=Path, default=Path("artifacts/evaluation/threshold.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/machine failure.csv"),
                        help="Original assigned CSV; pinned checksum must match")
    parser.add_argument("--reference", type=Path, default=Path("artifacts/evaluation/test_predictions"),
                        help="Local historical test-score Parquet; exact weighted-GBT reference digest must match")
    parser.add_argument("--verify-inputs-only", action="store_true",
                        help="Verify local raw/source/reference/holdout membership without Spark or model execution")
    parser.add_argument("--output", type=Path, required=True, help="Fresh local output and SQLite directory")
    parser.add_argument("--storage-root", help="Optional fresh local/HDFS root for source and checkpoint")
    parser.add_argument("--master", default=runtime_setting("SPARK_MASTER", "local[2]"))
    parser.add_argument("--records", type=int, default=480)
    parser.add_argument("--rows-per-file", type=int, default=8)
    parser.add_argument("--interval-seconds", type=float, default=1.5)
    parser.add_argument("--trigger", default="1 second")
    parser.add_argument("--max-files-per-trigger", type=int, default=4)
    parser.add_argument("--restart-after-batches", type=int, default=3)
    parser.add_argument("--outage-seconds", type=float, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    args = parser.parse_args()
    if (min(args.records, args.rows_per_file, args.max_files_per_trigger,
            args.restart_after_batches) <= 0 or args.restart_after_batches < 2
            or not all(math.isfinite(v) and v > 0 for v in
                       (args.interval_seconds, args.outage_seconds, args.timeout_seconds))
            or math.ceil(args.records / args.rows_per_file) < args.restart_after_batches + 3):
        parser.error("Use positive parameters, at least two completed batches and enough files for sustained replay")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        report = experiment(args)
    except Exception as exc:
        error = {
            "status": "failed_or_blocked", "experiment_id": args.output.name,
            "exception_type": type(exc).__name__, "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        (args.output / "status.json").write_text(json.dumps(error, indent=2) + "\n")
        raise
    if args.verify_inputs_only:
        (args.output / "preflight.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2))
    else:
        (args.output / "recovery.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"status": report["status"], "model_version": report["model_version"],
                          "pairwise_max_score_delta": report["pairwise_max_score_delta"]}, indent=2))


if __name__ == "__main__":
    main()
