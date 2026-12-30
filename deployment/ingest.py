"""Load the lecturer's CSV, quarantine invalid records, and verify Parquet storage."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F

from deployment.data_quality import CLEAN_FIELDS, RAW_FIELDS, RAW_SCHEMA, assess_snapshots, plot_quality, summarize_snapshots
from deployment.platform_utils import configure_spark_environment
from deployment.storage import normalize_uri, publish_parquet


def _parse_records(records, source_uri: str):
    for offset, line in records:
        if offset == 0:
            continue
        try:
            fields = next(csv.reader([line], strict=True))
            error = None if len(fields) == len(RAW_FIELDS) else "wrong_column_count"
        except csv.Error:
            fields, error = [], "invalid_csv_syntax"
        if error is not None:
            fields = [None] * len(RAW_FIELDS)
        yield (source_uri, offset, line, error, *fields)


def read_snapshot_csv(spark: SparkSession, source_uri: str | Path) -> DataFrame:
    """Read one CSV file with a checked header and retain each CSV record's byte offset."""
    source = normalize_uri(source_uri)
    jvm = spark.sparkContext._jvm
    source_path = jvm.org.apache.hadoop.fs.Path(source)
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    fs = source_path.getFileSystem(conf)
    if not fs.getFileStatus(source_path).isFile():
        raise ValueError(f"Pass the path of one snapshot CSV file: {source}")
    reader = jvm.java.io.BufferedReader(jvm.java.io.InputStreamReader(fs.open(source_path), "UTF-8"))
    try:
        header = reader.readLine()
    finally:
        reader.close()
    try:
        advertised_columns = next(csv.reader([(header or "").lstrip("\ufeff")], strict=True))
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV header: {source}") from exc
    if advertised_columns != list(RAW_FIELDS):
        raise ValueError(f"Unexpected CSV header. Expected {list(RAW_FIELDS)!r}; received {advertised_columns!r}")

    lines = spark.sparkContext.newAPIHadoopFile(
        source,
        "org.apache.hadoop.mapreduce.lib.input.TextInputFormat",
        "org.apache.hadoop.io.LongWritable",
        "org.apache.hadoop.io.Text",
    )
    parsed = lines.mapPartitions(lambda records: _parse_records(records, source))
    return spark.createDataFrame(parsed, RAW_SCHEMA)


def ingest_dataset(
    spark: SparkSession,
    source_uri: str | Path,
    storage_uri: str | Path,
    artifacts_dir: str | Path,
) -> dict:
    """Persist restricted clean columns and traceable quarantine rows."""
    assessed = assess_snapshots(read_snapshot_csv(spark, source_uri)).persist()
    try:
        summary = summarize_snapshots(assessed)
        if not summary["row_counts_reconciled"]:
            raise RuntimeError("Source count differs from clean plus quarantine")
        clean = assessed.where(F.col("disposition") == "accepted").select(*CLEAN_FIELDS)
        quarantine = assessed.where(F.col("disposition") != "accepted").select(
            "source_uri", "source_offset", "raw_csv", "source_udi", "disposition", "validation_errors"
        )
        summary["storage"] = publish_parquet(
            spark,
            clean,
            quarantine,
            storage_uri,
            expected_clean_rows=summary["clean_rows"],
            expected_quarantine_rows=summary["quarantine_rows"],
        )
    finally:
        assessed.unpersist()

    destination = Path(artifacts_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "data_quality.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_quality(summary, destination / "data_quality.png")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="CSV path or URI")
    parser.add_argument("--storage-uri", required=True, help="New root for clean and quarantine Parquet")
    parser.add_argument("--artifacts-dir", default="artifacts/ingestion", help="Local audit output directory")
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    configure_spark_environment()
    spark = (
        SparkSession.builder.appName("PredictiveMaintenanceSnapshotIngestion")
        .master(args.master)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        summary = ingest_dataset(spark, args.source, args.storage_uri, args.artifacts_dir)
        print(json.dumps(summary, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
