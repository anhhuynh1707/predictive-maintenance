"""Write and verify a complete, immutable snapshot ingestion on local FS or HDFS."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from pyspark.sql import DataFrame, SparkSession


def normalize_uri(uri: str | Path) -> str:
    value = str(uri)
    scheme = urlsplit(value).scheme
    if scheme not in {"", "file", "hdfs"}:
        raise ValueError(f"Storage requires a local path, file URI, or hdfs URI, got {scheme!r}")
    return value if scheme else str(Path(value).resolve())


def clean_uri(storage_uri: str | Path) -> str:
    return f"{normalize_uri(storage_uri).rstrip('/')}/clean"


def quarantine_uri(storage_uri: str | Path) -> str:
    return f"{normalize_uri(storage_uri).rstrip('/')}/quarantine"


def read_clean(spark: SparkSession, storage_uri: str | Path) -> DataFrame:
    return spark.read.parquet(clean_uri(storage_uri))


def publish_parquet(
    spark: SparkSession,
    clean: DataFrame,
    quarantine: DataFrame,
    storage_uri: str | Path,
    *,
    expected_clean_rows: int,
    expected_quarantine_rows: int,
) -> dict:
    """Publish both tables by renaming a verified staging directory on the same filesystem."""
    jvm = spark.sparkContext._jvm
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    path = jvm.org.apache.hadoop.fs.Path
    destination = path(normalize_uri(storage_uri))
    fs = destination.getFileSystem(conf)
    destination = fs.makeQualified(destination)
    if destination.getParent() is None or fs.exists(destination):
        raise FileExistsError(f"Use a new ingestion destination: {destination.toString()}")
    parent = destination.getParent()
    fs.mkdirs(parent)
    staging = path(parent, f".{destination.getName()}-ingest-{uuid4().hex}")
    staged_clean = path(staging, "clean").toString()
    staged_quarantine = path(staging, "quarantine").toString()

    try:
        clean.write.parquet(staged_clean)
        quarantine.write.parquet(staged_quarantine)
        for uri, expected_df, expected_count in (
            (staged_clean, clean, expected_clean_rows),
            (staged_quarantine, quarantine, expected_quarantine_rows),
        ):
            restored = spark.read.parquet(uri)
            if restored.dtypes != expected_df.dtypes or restored.count() != expected_count:
                raise RuntimeError(f"Parquet read-back schema or count did not match for {uri}")
        rename_options = spark.sparkContext._gateway.new_array(jvm.org.apache.hadoop.fs.Options.Rename, 1)
        rename_options[0] = jvm.org.apache.hadoop.fs.Options.Rename.NONE
        context = jvm.org.apache.hadoop.fs.FileContext.getFileContext(destination.toUri(), conf)
        context.rename(staging, destination, rename_options)
    finally:
        if fs.exists(staging):
            fs.delete(staging, True)

    clean_output = path(destination, "clean").toString()
    quarantine_output = path(destination, "quarantine").toString()
    clean_count = spark.read.parquet(clean_output).count()
    quarantine_count = spark.read.parquet(quarantine_output).count()
    if (clean_count, quarantine_count) != (expected_clean_rows, expected_quarantine_rows):
        raise RuntimeError("Published Parquet counts changed after read-back")
    return {
        "filesystem": destination.toUri().getScheme(),
        "clean_uri": clean_output,
        "quarantine_uri": quarantine_output,
        "clean_read_back_rows": clean_count,
        "quarantine_read_back_rows": quarantine_count,
        "read_back_verified": True,
    }
