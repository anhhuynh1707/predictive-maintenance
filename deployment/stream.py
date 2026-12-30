"""Score a checkpointed Spark file stream and persist predictions and maintenance alerts."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import signal
import time
from typing import TYPE_CHECKING

from deployment.environment import runtime_setting
from deployment.alerts import AlertStore
from deployment.platform_utils import configure_spark_environment, is_windows
from deployment.replay import SparkFileLocation

if TYPE_CHECKING:
    from pyspark.ml import PipelineModel
    from pyspark.sql.types import StructType


@dataclass(frozen=True)
class ScoringBundle:
    model: "PipelineModel"
    model_uri: str
    model_version: str
    input_schema: "StructType"
    threshold: float
    positive_class_index: int


def spark_session(name, master=None, *, shuffle_partitions=None):
    from pyspark import SparkConf
    from pyspark.sql import SparkSession

    configure_spark_environment()

    conf = SparkConf()
    builder = SparkSession.builder.appName(name)
    builder = builder.master(master or runtime_setting("SPARK_MASTER") or conf.get("spark.master", "local[2]"))
    builder = builder.config("spark.sql.session.timeZone", "UTC")
    if shuffle_partitions is not None:
        builder = builder.config("spark.sql.shuffle.partitions", shuffle_partitions)
    return builder.getOrCreate()


def load_manifest(manifest_path):
    from pyspark.sql.types import StructType

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    model_version = manifest.get("model_version")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("The model manifest requires a non-empty model_version.")
    if manifest.get("positive_class_index") != 1:
        raise ValueError("The model manifest must identify class 1 as the positive class.")
    schema = StructType.fromJson(manifest["input_schema"])
    names = schema.fieldNames()
    reserved = {"event_id", "event_time", "published_at", "label", "features", "prediction", "probability"}
    if not names or len(names) != len(set(names)) or reserved.intersection(names):
        raise ValueError("The model input schema must contain unique, label-free sensor fields only.")
    return manifest, schema


def load_scoring_bundle(spark, model_uri, manifest_path, threshold_path):
    from pyspark.ml import PipelineModel

    manifest, schema = load_manifest(manifest_path)
    policy = json.loads(Path(threshold_path).read_text(encoding="utf-8"))
    model_version = manifest["model_version"]
    if policy.get("model_version") != model_version:
        raise ValueError("The alert policy and model manifest must have the same model_version.")
    threshold = policy.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("The frozen threshold must be between 0 and 1.")
    resolved_model_uri = SparkFileLocation(spark, model_uri).uri
    model = PipelineModel.load(resolved_model_uri)
    return ScoringBundle(model, resolved_model_uri, model_version, schema, threshold, 1)


def stream_schema(input_schema):
    from pyspark.sql.types import StringType, StructField, StructType, TimestampType

    return StructType([
        StructField("event_id", StringType(), False),
        StructField("event_time", TimestampType(), False),
        StructField("published_at", TimestampType(), False),
        *input_schema.fields,
    ])


def score_records(records, bundle):
    """Apply exactly the persisted model to batch rows or one streaming micro-batch."""
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    metadata = [column for column in ("event_id", "event_time", "published_at") if column in records.columns]
    model_rows = records.select(*metadata, *bundle.input_schema.fieldNames())
    scored = bundle.model.transform(model_rows)
    return scored.select(
        *metadata, vector_to_array("probability")[bundle.positive_class_index].alias("probability"),
    )


def paths_overlap(input_uri, checkpoint_uri):
    """Compare qualified path prefixes without changing persisted checkpoint identities."""
    # Windows local filesystems commonly ignore case. HDFS remains case-sensitive,
    # and the original Hadoop-qualified URI still identifies the SQLite binding.
    if is_windows() and input_uri.startswith("file:") and checkpoint_uri.startswith("file:"):
        input_uri, checkpoint_uri = input_uri.casefold(), checkpoint_uri.casefold()
    source_prefix = input_uri.rstrip("/") + "/"
    checkpoint_prefix = checkpoint_uri.rstrip("/") + "/"
    return checkpoint_prefix.startswith(source_prefix) or source_prefix.startswith(checkpoint_prefix)


def start_stream(
    spark, bundle, input_uri, checkpoint_uri, store, *, trigger="2 seconds", max_files_per_trigger=1,
):
    from pyspark.sql import functions as F

    if max_files_per_trigger < 1:
        raise ValueError("The stream must process at least one file per trigger.")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    input_location = SparkFileLocation(spark, input_uri)
    checkpoint = SparkFileLocation(spark, checkpoint_uri)
    if paths_overlap(input_location.uri, checkpoint.uri):
        raise ValueError("The input and checkpoint must be separate directories.")
    if checkpoint.filesystem.exists(checkpoint.child("metadata")) and not store.has_binding(checkpoint.uri):
        raise ValueError("Recover this checkpoint with its original local prediction database.")

    input_location.ensure_directory()
    store.bind_stream(
        checkpoint.uri, input_location.uri, bundle.model_uri, bundle.model_version, bundle.threshold,
    )

    def write_micro_batch(batch, batch_id):
        scored = score_records(batch, bundle).select(
            "event_id", "probability",
            F.date_format("event_time", "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX").alias("event_time"),
            F.date_format("published_at", "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX").alias("published_at"),
        )

        def prediction_rows():
            for row in scored.toLocalIterator():
                yield row.asDict()

        store.write_batch(
            checkpoint.uri, batch_id, bundle.model_version, bundle.threshold,
            prediction_rows(),
        )

    records = (
        spark.readStream.schema(stream_schema(bundle.input_schema))
        .option("maxFilesPerTrigger", max_files_per_trigger)
        .option("mode", "FAILFAST")
        .json(input_location.uri)
    )
    return (
        records.writeStream.outputMode("append")
        .option("checkpointLocation", checkpoint.uri)
        .trigger(processingTime=trigger)
        .foreachBatch(write_micro_batch)
        .start()
    )


def capture_progress(query, store):
    entries = []
    for entry in query.recentProgress:
        progress = json.loads(entry.json)
        for metric in ("inputRowsPerSecond", "processedRowsPerSecond"):
            value = progress.get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                progress[metric] = None
        entries.append(progress)
    store.record_progress(entries)


def wait_for_count(query, store, expected_count, *, timeout_seconds=120):
    """Wait for a bounded replay to commit enough unique predictions."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        capture_progress(query, store)
        if not query.isActive:
            raise RuntimeError(f"The stream terminated before replay completed: {query.exception()}.")
        if store.counts()["predictions"] >= expected_count:
            return
        time.sleep(0.2)
    raise TimeoutError(f"The stream did not persist {expected_count} predictions in {timeout_seconds} seconds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Saved Spark PipelineModel path or URI.")
    parser.add_argument("--manifest", required=True, help="Model manifest JSON on the driver.")
    parser.add_argument("--threshold", required=True, help="Frozen alert policy JSON on the driver.")
    parser.add_argument("--input", required=True, help="File or HDFS stream input directory.")
    parser.add_argument("--checkpoint", required=True, help="Durable Spark checkpoint directory.")
    parser.add_argument("--database", required=True, help="Durable local SQLite database path on the driver.")
    parser.add_argument("--master", help="Spark master, or use the submitted Spark configuration.")
    parser.add_argument("--trigger", default="2 seconds")
    parser.add_argument("--max-files-per-trigger", type=int, default=1)
    args = parser.parse_args()
    shutdown_signals = [signal.SIGINT, signal.SIGTERM]
    # Ctrl+Break is a distinct supported console signal on native Windows.
    if hasattr(signal, "SIGBREAK"):
        shutdown_signals.append(signal.SIGBREAK)
    previous_handlers = {kind: signal.getsignal(kind) for kind in shutdown_signals}
    spark = spark_session("Predictive Maintenance streaming", args.master)
    query = None
    shutdown_requested = False

    def request_shutdown(_signum, _frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    try:
        # PySpark installs its own SIGINT handler at startup. Calling Py4J from
        # a signal handler can reenter an active gateway read.
        for kind in previous_handlers:
            signal.signal(kind, request_shutdown)
        store = AlertStore(args.database)
        bundle = load_scoring_bundle(spark, args.model, args.manifest, args.threshold)
        query = start_stream(
            spark, bundle, args.input, args.checkpoint, store,
            trigger=args.trigger, max_files_per_trigger=args.max_files_per_trigger,
        )
        print(f"Streaming query {query.id} is active for model {bundle.model_version}.", flush=True)
        while not shutdown_requested and not query.awaitTermination(1):
            if not shutdown_requested:
                capture_progress(query, store)
        if shutdown_requested:
            print("Stopping the stream; keep its checkpoint and prediction database for restart.", flush=True)
    finally:
        try:
            if query is not None:
                if query.isActive:
                    query.stop()
                capture_progress(query, store)
        finally:
            try:
                spark.stop()
            finally:
                for kind, handler in previous_handlers.items():
                    signal.signal(kind, handler)


if __name__ == "__main__":
    main()
