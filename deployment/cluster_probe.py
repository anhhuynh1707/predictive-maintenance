"""Verify actual executor task participation and Spark Parquet storage on HDFS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from pyspark.sql import SparkSession, functions as F

from deployment.environment import runtime_setting
from deployment.platform_utils import configure_spark_environment
from deployment.standalone import read_local_json


def verify_cluster(uri: str, expected_executors: int) -> dict:
    master = runtime_setting("SPARK_MASTER")
    if not master:
        raise SystemExit("Set PREDICTIVE_MAINTENANCE_SPARK_MASTER to the standalone Spark master URI.")
    rows = 240_000
    configure_spark_environment()
    spark = (
        SparkSession.builder.master(master).appName("Predictive-Maintenance-HDFS-Executor-Probe")
        .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.memory", "768m").config("spark.executor.memory", "512m")
        .config("spark.executor.cores", "1").config("spark.cores.max", str(expected_executors))
        .config("spark.scheduler.minRegisteredResourcesRatio", "1.0")
        .config("spark.scheduler.maxRegisteredResourcesWaitingTime", "20s")
        .config("spark.sql.session.timeZone", "UTC").config("spark.ui.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        spark.range(rows, numPartitions=12).write.mode("errorifexists").parquet(uri)
        observed = spark.read.parquet(uri).agg(F.count("id"), F.sum("id")).first()
        expected_sum = rows * (rows - 1) // 2
        if tuple(observed) != (rows, expected_sum):
            raise AssertionError(f"Parquet read-back differs from source: {observed!r}")
        context = spark.sparkContext
        endpoint = f"{context.uiWebUrl}/api/v1/applications/{context.applicationId}/executors"
        deadline = time.monotonic() + 12
        participants = []
        while time.monotonic() < deadline:
            participants = [
                {
                    "executor_id": entry["id"],
                    "host_port": entry["hostPort"],
                    "completed_tasks": entry["completedTasks"],
                }
                for entry in read_local_json(endpoint)
                if entry["id"] != "driver" and entry["completedTasks"] > 0
            ]
            if len(participants) >= expected_executors:
                break
            time.sleep(0.4)
        if len(participants) < expected_executors:
            raise AssertionError(f"Only these executors completed tasks: {participants!r}")
        return {
            "master": master, "topology": "single host", "spark_version": spark.version,
            "application_id": context.applicationId, "parquet_uri": uri,
            "written_rows": rows, "read_rows": observed[0], "read_id_sum": observed[1],
            "participating_executors": participants,
        }
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", required=True, help="An unused HDFS Parquet destination")
    parser.add_argument("--expected-executors", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.uri.startswith("hdfs://"):
        parser.error("--uri must point to HDFS")
    result = verify_cluster(args.uri, args.expected_executors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
