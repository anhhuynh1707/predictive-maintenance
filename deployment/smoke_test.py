"""Verify a PySpark session and an exact Parquet round trip to a storage URI."""

import argparse
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from pyspark.sql import SparkSession

from deployment.platform_utils import configure_spark_environment, spark_child_uri


def verify(spark, storage_uri, keep_data=False):
    rows = [(1, "valid"), (2, "storage-probe"), (3, None)]
    probe_uri = spark_child_uri(storage_uri, f"smoke-{uuid4().hex}")
    spark.createDataFrame(rows, "id INT, probe STRING").write.parquet(probe_uri)
    actual = [(row.id, row.probe) for row in spark.read.parquet(probe_uri).orderBy("id").collect()]
    if actual != rows:
        raise RuntimeError(f"Parquet round trip differed: {actual!r}")

    jvm = spark.sparkContext._jvm
    HadoopPath = jvm.org.apache.hadoop.fs.Path
    path = HadoopPath(probe_uri)
    fs = path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    result = {
        "spark": spark.version,
        "master": spark.sparkContext.master,
        "java": jvm.java.lang.System.getProperty("java.version"),
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "file_system": fs.getUri().toString(),
        "probe_uri": probe_uri,
        "expected_rows": len(rows),
        "matching_rows": len(actual),
    }
    if not keep_data:
        result["probe_removed"] = bool(fs.delete(path, True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", help="Directory URI for the round trip, such as hdfs://127.0.0.1:19000/predictive-maintenance")
    parser.add_argument("--master", default="local[2]")
    parser.add_argument("--keep-data", action="store_true", help="Keep the probe on a specified --storage URI")
    args = parser.parse_args()
    if args.keep_data and not args.storage:
        parser.error("--keep-data requires an explicit --storage URI")

    configure_spark_environment()
    spark = (
        SparkSession.builder.master(args.master).appName("predictive-maintenance-storage-smoke-test")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        if args.storage:
            result = verify(spark, args.storage, args.keep_data)
        else:
            with TemporaryDirectory(prefix="predictive-maintenance-spark-storage-") as directory:
                result = verify(spark, Path(directory).resolve())
        json.dump(result, sys.stdout, indent=2)
        print()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
