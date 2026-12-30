"""Exercise the frozen model, HDFS replay, checkpoint recovery and dashboard."""

import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

from pyspark.sql import functions as F

from deployment.alerts import AlertStore
from deployment.evaluate import load_frozen_policy
from deployment.monitoring import make_handler
from deployment.platform_utils import spark_child_uri
from deployment.replay import SparkFileLocation, replay_records
from deployment.splitting import load_split
from deployment.stream import (
    capture_progress, load_scoring_bundle, score_records, spark_session, start_stream, wait_for_count,
)


def acknowledge_in_dashboard(store, alert):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = build_opener(ProxyHandler({}))
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with client.open(f"{base}/", timeout=5) as page:
            assert page.status == 200 and b"dashboard.js" in page.read()
        with client.open(f"{base}/api/dashboard", timeout=5) as response:
            snapshot = json.load(response)
        assert snapshot["counts"]["alerts"] == store.counts()["alerts"]
        message = {key: alert[key] for key in ("event_id", "model_version")}
        request = Request(f"{base}/api/acknowledge", json.dumps(message).encode(),
                          headers={"Content-Type": "application/json"})
        with client.open(request, timeout=5) as response:
            assert json.load(response) == {"alert_status": "acknowledged"}
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def verify(args):
    policy, policy_hash = load_frozen_policy(args.policy)
    model_root = args.model_root / policy["model_version"]
    spark = spark_session("Predictive Maintenance frozen HDFS scoring verification", shuffle_partitions=4)
    spark.sparkContext.setLogLevel("WARN")
    query = None
    try:
        location = SparkFileLocation(spark, args.hdfs_run)
        if location.filesystem.exists(location.path):
            raise FileExistsError("Choose a new HDFS verification run path")
        args.runtime.mkdir(parents=True, exist_ok=False)
        database = args.runtime / "predictions.sqlite"
        input_uri = spark_child_uri(location.uri, "input")
        checkpoint = spark_child_uri(location.uri, "checkpoint")
        bundle = load_scoring_bundle(spark, model_root / "pipeline", model_root / "manifest.json", args.policy)
        holdout = load_split(spark, args.splits, "test").select("event_id", *bundle.input_schema.fieldNames())
        reference = {row.event_id: row.probability for row in score_records(holdout, bundle).collect()}
        first_half = holdout.orderBy("event_id").limit(len(reference) // 2)
        store = AlertStore(database)
        query = start_stream(spark, bundle, input_uri, checkpoint, store,
                             trigger="1 second", max_files_per_trigger=3)
        assert query.isActive and store.counts()["predictions"] == 0
        first = replay_records(first_half, bundle.input_schema, input_uri, rows_per_file=125)
        wait_for_count(query, store, first.rows)
        query.processAllAvailable()
        capture_progress(query, store)
        assert store.counts()["predictions"] == first.rows
        alert = store.alerts(limit=1)[0]
        acknowledge_in_dashboard(store, alert)
        query_id = query.id
        query.stop()

        store = AlertStore(database)
        query = start_stream(spark, bundle, input_uri, checkpoint, store,
                             trigger="1 second", max_files_per_trigger=3)
        assert query.id == query_id
        rest = holdout.join(first_half.select("event_id"), "event_id", "left_anti")
        duplicate = first_half.where(F.col("event_id") == alert["event_id"])
        second = replay_records(rest.unionByName(duplicate), bundle.input_schema, input_uri, rows_per_file=125)
        wait_for_count(query, store, len(reference))
        query.processAllAvailable()
        capture_progress(query, store)
        counts = store.counts()
        expected_alerts = {event for event, score in reference.items() if score >= bundle.threshold}
        actual = {row["event_id"]: row for row in store.predictions()}
        assert actual.keys() == reference.keys()
        delta = max(abs(row["probability"] - reference[event]) for event, row in actual.items())
        assert delta <= 1e-10
        assert {event for event, row in actual.items() if row["alert_status"]} == expected_alerts
        assert actual[alert["event_id"]]["alert_status"] == "acknowledged"
        assert all(row["event_time"] and row["processing_time"] for row in actual.values())
        processed = sum(batch["numInputRows"] for batch in store.progress())
        assert processed == first.rows + second.rows == len(reference) + 1
        assert load_frozen_policy(args.policy)[1] == policy_hash
        return {
            "spark_version": spark.version, "model_version": bundle.model_version,
            "threshold": bundle.threshold, "threshold_policy_sha256": policy_hash,
            "storage": "HDFS", "input_uri": input_uri, "checkpoint_uri": checkpoint,
            "query_id": str(query.id), "same_checkpoint_query_identity": True,
            "first_replay_rows": first.rows, "first_replay_files": first.files,
            "second_replay_rows": second.rows, "second_replay_files": second.files,
            "processed_input_rows_including_duplicate": processed,
            "batch_stream_max_absolute_probability_delta": delta, "probability_tolerance": 1e-10,
            "acknowledgement_preserved_after_duplicate": True, "dashboard_http_verified": True,
            "simulated_event_time": True, "sink": counts,
        }
    finally:
        try:
            if query is not None and query.isActive:
                query.stop()
        finally:
            spark.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("artifacts/evaluation/threshold.json"))
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--splits", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--hdfs-run", required=True)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.hdfs_run.startswith("hdfs://"):
        parser.error("--hdfs-run must be a new hdfs:// location")
    evidence = json.dumps(verify(args), indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(evidence, encoding="utf-8")
    print(evidence, end="")


if __name__ == "__main__":
    main()
