"""Run an isolated streaming integration test using a synthetic model and sensor rows."""

import json
from pathlib import Path
import tempfile

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler
from pyspark.sql.types import DoubleType, StructField, StructType

from deployment.alerts import AlertStore
from deployment.monitoring import dashboard_snapshot
from deployment.platform_utils import spark_path
from deployment.replay import replay_records
from deployment.stream import capture_progress, load_scoring_bundle, score_records, spark_session, start_stream, wait_for_count


def main():
    # Exercise a local path with spaces and keep the temporary files available
    # until both the query and Spark have stopped (important on Windows).
    with tempfile.TemporaryDirectory(prefix="predictive-maintenance synthetic stream-") as directory:
        spark = spark_session("Predictive Maintenance synthetic stream verification", shuffle_partitions=2)
        query = None
        try:
            spark.sparkContext.setLogLevel("WARN")
            root = Path(directory)
            training = spark.createDataFrame(
                [(-4.0, 0.0), (-3.0, 0.0), (-2.0, 0.0), (-1.0, 0.0),
                 (1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0)],
                ["synthetic_sensor", "label"],
            )
            model_path = str(root / "model")
            Pipeline(stages=[
                VectorAssembler(inputCols=["synthetic_sensor"], outputCol="features"),
                LogisticRegression(maxIter=8),
            ]).fit(training).write().save(spark_path(model_path))
            model_version = "synthetic-fixture-v1"
            input_schema = StructType([StructField("synthetic_sensor", DoubleType(), False)])
            manifest_path, threshold_path = root / "manifest.json", root / "threshold.json"
            manifest_path.write_text(json.dumps({
                "model_version": model_version, "positive_class_index": 1, "input_schema": input_schema.jsonValue(),
            }))
            threshold_path.write_text(json.dumps({"model_version": model_version, "threshold": 0.5}))
            bundle = load_scoring_bundle(spark, model_path, manifest_path, threshold_path)
            database, input_uri, checkpoint = root / "predictions.db", str(root / "input"), str(root / "checkpoint")
            store = AlertStore(database)
            first = spark.createDataFrame(
                [("synthetic-high", 2.2, 1.0), ("synthetic-low", -2.2, 0.0)],
                ["event_id", "synthetic_sensor", "label"],
            )
            query = start_stream(spark, bundle, input_uri, checkpoint, store, trigger="1 second")
            assert query.isActive and store.counts()["predictions"] == 0
            publications = []
            first_replay = replay_records(
                first, bundle.input_schema, input_uri, rows_per_file=1,
                on_publish=lambda ids, visible_at: publications.append((ids, visible_at)),
            )
            assert first_replay.rows == first_replay.files == 2
            assert publications[0] == (("synthetic-high",), first_replay.first_published_at)
            assert publications[1] == (("synthetic-low",), first_replay.last_published_at)
            for path in Path(input_uri).glob("*.json"):
                assert "label" not in json.loads(path.read_text())
            wait_for_count(query, store, 2)
            query.processAllAvailable()
            capture_progress(query, store)
            batch = {row.event_id: row.probability for row in score_records(first, bundle).collect()}
            delta = max(abs(row["probability"] - batch[row["event_id"]]) for row in store.predictions())
            assert delta <= 1e-10, delta
            assert store.counts() == {"predictions": 2, "alerts": 1, "open_alerts": 1}
            assert store.acknowledge("synthetic-high", model_version)
            first_query_id = query.id
            query.stop()

            restarted = AlertStore(database)
            query = start_stream(spark, bundle, input_uri, checkpoint, restarted, trigger="1 second")
            assert query.id == first_query_id
            second = spark.createDataFrame(
                [("synthetic-high", 2.2), ("synthetic-new-high", 3.2)], ["event_id", "synthetic_sensor"]
            )
            replay_records(second, bundle.input_schema, input_uri, rows_per_file=1)
            wait_for_count(query, restarted, 3)
            query.processAllAvailable()
            capture_progress(query, restarted)
            snapshot = dashboard_snapshot(restarted)
            assert snapshot["counts"] == {"predictions": 3, "alerts": 2, "open_alerts": 1}
            assert {row["event_id"]: row["alert_status"] for row in snapshot["alerts"]} == {
                "synthetic-new-high": "open", "synthetic-high": "acknowledged",
            }
            assert snapshot["latest_batch"]["numInputRows"] > 0
            assert snapshot["recent_p95_latency_ms"] >= 0
            assert all(row["event_time"] and row["processing_time"] for row in snapshot["predictions"])
            query.stop()
            print(json.dumps({
                "source": "synthetic fixture", "spark": spark.version, "same_checkpoint_identity": True,
                "batch_stream_max_abs_probability_delta": delta, "initial_new_files": first_replay.files,
                "after_restart": snapshot["counts"], "persisted_progress_batches": len(snapshot["progress"]),
            }))
        finally:
            try:
                if query is not None and query.isActive:
                    query.stop()
            finally:
                spark.stop()


if __name__ == "__main__":
    main()
