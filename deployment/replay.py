"""Publish bounded, label-free JSON arrivals from held-out Spark rows."""

import argparse
from dataclasses import asdict, dataclass
from itertools import islice
import json
import time
from uuid import uuid4

from deployment.alerts import utc_now
from deployment.platform_utils import spark_path


class SparkFileLocation:
    """Resolve file and HDFS paths using the active Spark Hadoop configuration."""

    def __init__(self, spark, uri):
        self.path_type = spark._jvm.org.apache.hadoop.fs.Path
        path = self.path_type(spark_path(uri))
        self.filesystem = path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
        self.path = self.filesystem.makeQualified(path)
        self.uri = self.path.toString()

    def child(self, name):
        return self.path_type(self.path, name)

    def ensure_directory(self):
        if not self.filesystem.mkdirs(self.path):
            raise OSError(f"Could not create replay input directory {self.uri}.")

    def publish(self, payload):
        """Write in the destination filesystem, then rename after closing the staged file."""
        if self.path.toUri().getScheme() not in {"file", "hdfs"}:
            raise ValueError("Atomic replay publication supports file and HDFS destinations.")
        name = f"readings-{uuid4().hex}.json"
        staging = self.child(f".{name}.partial")
        destination = self.child(name)
        try:
            with self._output_stream(staging) as output:
                output.write(bytearray(payload))
            if not self.filesystem.rename(staging, destination):
                raise OSError(f"Could not publish complete replay file {destination}.")
        except Exception:
            self.filesystem.delete(staging, False)
            raise
        return destination.toString()

    def _output_stream(self, path):
        from contextlib import closing

        return closing(self.filesystem.create(path, False))


@dataclass(frozen=True)
class ReplayResult:
    rows: int
    files: int
    first_published_at: str | None
    last_published_at: str | None


def replay_records(
    records, input_schema, input_uri, *, rows_per_file=32, interval_seconds=0.2, limit=None, on_publish=None,
):
    """Publish rows in stable event-ID order, preserving actual event time when available."""
    from pyspark.sql import functions as F

    if rows_per_file < 1 or interval_seconds < 0 or (limit is not None and limit < 0):
        raise ValueError("Use positive rows per file, nonnegative interval and optional nonnegative limit.")
    expected = ["event_id", *input_schema.fieldNames()]
    missing = set(expected).difference(records.columns)
    if missing:
        raise ValueError(f"Replay records are missing columns: {', '.join(sorted(missing))}.")

    publisher = SparkFileLocation(records.sparkSession, input_uri)
    publisher.ensure_directory()
    fields = [F.col("event_id").cast("string").alias("event_id")]
    fields.extend(F.col(field.name).cast(field.dataType).alias(field.name) for field in input_schema)
    if "event_time" in records.columns:
        fields.append(F.col("event_time").cast("timestamp").alias("event_time"))
    ordered = records.select(*fields).orderBy("event_id")
    if limit is not None:
        ordered = ordered.limit(limit)
    rows = ordered.select(
        F.to_json(F.struct(*ordered.columns), {"ignoreNullFields": "false", "timeZone": "UTC"}).alias("payload")
    ).toLocalIterator()

    first_published_at = last_published_at = None
    previous_publication = None
    row_count = file_count = 0
    for part in iter(lambda: list(islice(rows, rows_per_file)), []):
        if previous_publication is not None:
            time.sleep(max(0.0, interval_seconds - (time.monotonic() - previous_publication)))
        previous_publication = time.monotonic()
        published_at = utc_now()
        lines = []
        event_ids = []
        for row in part:
            reading = json.loads(row.payload)
            if not reading["event_id"]:
                raise ValueError("Every replay record requires a non-empty event_id.")
            event_ids.append(reading["event_id"])
            if not reading.get("event_time"):
                reading["event_time"] = published_at
            reading["published_at"] = published_at
            lines.append(json.dumps(reading, separators=(",", ":"), allow_nan=False))
        publisher.publish(("\n".join(lines) + "\n").encode("utf-8"))
        visible_at = utc_now()
        if on_publish is not None:
            on_publish(tuple(event_ids), visible_at)
        first_published_at = first_published_at or visible_at
        last_published_at = visible_at
        row_count += len(part)
        file_count += 1
    return ReplayResult(row_count, file_count, first_published_at, last_published_at)


def main():
    from deployment.stream import load_manifest, spark_session

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Held-out Parquet dataset with stable event IDs.")
    parser.add_argument("--manifest", required=True, help="Model manifest with its input schema.")
    parser.add_argument("--input", required=True, help="File or HDFS stream input directory.")
    parser.add_argument("--master", help="Spark master, or use the submitted Spark configuration.")
    parser.add_argument("--rows-per-file", type=int, default=32)
    parser.add_argument("--interval-seconds", type=float, default=0.2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    spark = spark_session("Predictive Maintenance replay", args.master)
    try:
        _, input_schema = load_manifest(args.manifest)
        result = replay_records(
            spark.read.parquet(spark_path(args.source)), input_schema, args.input,
            rows_per_file=args.rows_per_file, interval_seconds=args.interval_seconds, limit=args.limit,
        )
        print(json.dumps(asdict(result)))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
