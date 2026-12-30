"""Measure partition skew in an offline synthetic Spark sort-merge join."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time

from deployment.environment import runtime_setting
from deployment.platform_utils import configure_spark_environment
from deployment.standalone import read_local_json


def spark_session(name, master):
    from pyspark.sql import SparkSession

    configure_spark_environment()
    builder = (
        SparkSession.builder.master(master).appName(name)
        .config("spark.driver.memory", "768m").config("spark.ui.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
    )
    if master.startswith("spark://127.0.0.1"):
        builder = (
            builder.config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.executor.memory", "512m").config("spark.executor.cores", "1")
            .config("spark.cores.max", runtime_setting("SPARK_CORES_MAX", "2"))
            .config("spark.scheduler.minRegisteredResourcesRatio", "1.0")
            .config("spark.scheduler.maxRegisteredResourcesWaitingTime", "20s")
        )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def app_endpoint(spark) -> str:
    context = spark.sparkContext
    return f"{context.uiWebUrl}/api/v1/applications/{context.applicationId}"


def executor_tasks(spark) -> dict:
    return {
        executor["id"]: {"host_port": executor["hostPort"], "completed_tasks": executor["completedTasks"]}
        for executor in read_local_json(f"{app_endpoint(spark)}/allexecutors")
    }


def grouped_tasks(spark, job_group: str, *, excluded_jobs: set[int] | None = None) -> dict:
    tracker = spark.sparkContext.statusTracker()
    job_ids = set(tracker.getJobIdsForGroup(job_group)) - (excluded_jobs or set())
    jobs = [tracker.getJobInfo(job_id) for job_id in job_ids]
    stage_ids = {stage for job in jobs if job is not None for stage in job.stageIds}
    endpoint = app_endpoint(spark)
    executor_counts = Counter()
    stages = []
    durations = []
    if not stage_ids:
        return {"job_ids": sorted(job_ids), "stages": stages, "executor_completed_tasks": {}, "task_duration_max_ms": None}
    for stage in read_local_json(f"{endpoint}/stages?status=complete"):
        if stage["stageId"] not in stage_ids:
            continue
        stage_endpoint = f"{endpoint}/stages/{stage['stageId']}/{stage['attemptId']}"
        tasks = read_local_json(f"{stage_endpoint}/taskList?status=success&length={stage['numCompleteTasks']}")
        executor_counts.update(task["executorId"] for task in tasks)
        task_durations = [task["duration"] for task in tasks if task.get("duration") is not None]
        durations.extend(task_durations)
        stages.append({
            "stage_id": stage["stageId"], "stage_attempt": stage["attemptId"],
            "completed_tasks": len(tasks), "task_duration_max_ms": max(task_durations, default=None),
            "input_records": stage.get("inputRecords", 0),
            "shuffle_read_records": stage.get("shuffleReadRecords", 0),
            "executor_ids": sorted({task["executorId"] for task in tasks}),
        })
    return {
        "job_ids": sorted(job_ids), "stages": sorted(stages, key=lambda stage: stage["stage_id"]),
        "executor_completed_tasks": dict(executor_counts), "task_duration_max_ms": max(durations, default=None),
    }


def skew_join(spark, rows, salts, salted):
    from pyspark.sql import functions as F

    # Nine out of every ten generated facts share the hot key.
    facts = spark.range(rows).select(
        "id",
        F.when(F.col("id") % 10 != 0, F.lit(0)).otherwise(1 + F.pmod(F.col("id"), F.lit(127))).alias("key"),
        (F.col("id") % 101).alias("measurement"),
    )
    dimension = spark.range(128).select(F.col("id").alias("key"), ((F.col("id") % 11) + 1).alias("factor"))
    keys = ["key"]
    if salted:
        facts = facts.withColumn("salt", F.when(
            F.col("key") == 0, F.pmod(F.xxhash64("id"), F.lit(salts)),
        ).otherwise(F.lit(0)).cast("int"))
        dimension = dimension.withColumn("salt", F.explode(F.when(
            F.col("key") == 0, F.sequence(F.lit(0), F.lit(salts - 1)),
        ).otherwise(F.array(F.lit(0)))))
        keys.append("salt")

    return (
        facts.hint("merge").join(dimension.hint("merge"), keys)
        .select("key", "id", (F.col("measurement") * F.col("factor")).alias("value"))
    )


def trial(spark, rows: int, salts: int, partitions: int, salted: bool, group: str) -> tuple[dict, dict]:
    from pyspark.sql import functions as F

    context = spark.sparkContext
    joined = skew_join(spark, rows, salts, salted)
    counts = joined.withColumn("partition", F.spark_partition_id()).groupBy("partition", "key").agg(
        F.count("*").alias("rows"), F.sum("id").alias("id_sum"), F.sum("value").alias("value_sum"),
    )
    job_properties = ("spark.jobGroup.id", "spark.job.description", "spark.job.interruptOnCancel")
    previous = {key: context.getLocalProperty(key) for key in job_properties}
    context.setJobGroup(group, "Measure synthetic hot-key sort-merge join")
    started = time.perf_counter()
    try:
        observations = counts.collect()
    finally:
        for key, value in previous.items():
            context.setLocalProperty(key, value)
    elapsed_ms = (time.perf_counter() - started) * 1000
    partitions_seen = Counter()
    totals = {}
    for row in observations:
        partitions_seen[row.partition] += row.rows
        row_count, id_sum, value_sum = totals.get(row.key, (0, 0, 0))
        totals[row.key] = (row_count + row.rows, id_sum + row.id_sum, value_sum + row.value_sum)
    partition_rows = [partitions_seen[partition] for partition in range(partitions)]
    if sum(partition_rows) != rows or sum(value[1] for value in totals.values()) != rows * (rows - 1) // 2:
        raise ValueError("Synthetic join output differs from the generated fact cardinality or ID checksum.")
    return ({
        "elapsed_ms": elapsed_ms,
        "rows_per_join_partition": partition_rows,
        "largest_partition_rows": max(partition_rows),
        "largest_partition_share": max(partition_rows) / rows,
        "hot_key_rows": totals[0][0],
        "output_rows": sum(partition_rows),
        "output_value_sum": sum(value[2] for value in totals.values()),
    }, totals)


def run_skew(args) -> dict:
    spark = spark_session("Predictive-Maintenance-Offline-Skew", args.master)
    spark.conf.set("spark.sql.shuffle.partitions", str(args.partitions))
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    try:
        for salted in (False, True):
            trial(spark, args.rows, args.salts, args.partitions, salted, f"warmup-{salted}")
        runs = []
        expected = None
        for repetition in range(1, args.repetitions + 1):
            strategies = (False, True) if repetition % 2 else (True, False)
            for salted in strategies:
                strategy = "salted" if salted else "unsalted"
                group = f"skew-{strategy}-{repetition}"
                result, totals = trial(spark, args.rows, args.salts, args.partitions, salted, group)
                if expected is None:
                    expected = totals
                elif expected != totals:
                    raise ValueError("Salting changed per-key row counts or value checksums.")
                tasks = grouped_tasks(spark, group)
                if not tasks["stages"] or tasks["task_duration_max_ms"] is None:
                    raise RuntimeError("No actual task timing was available from Spark's application API.")
                runs.append({"strategy": strategy, "repetition": repetition, **result, "tasks": tasks})
        summary = {}
        for strategy in ("unsalted", "salted"):
            selected = [run for run in runs if run["strategy"] == strategy]
            summary[strategy] = {
                "median_wall_ms": statistics.median(run["elapsed_ms"] for run in selected),
                "median_task_max_ms": statistics.median(run["tasks"]["task_duration_max_ms"] for run in selected),
                "median_largest_partition_share": statistics.median(run["largest_partition_share"] for run in selected),
            }
        report = {
            "experiment": "separate offline synthetic hot-key sort-merge join",
            "spark_version": spark.version,
            "master": spark.sparkContext.master,
            "application_id": spark.sparkContext.applicationId,
            "rows": args.rows, "partitions": args.partitions, "salt_buckets": args.salts,
            "adaptive_query_execution": False, "broadcast_join": False,
            "repetitions": args.repetitions, "per_key_counts_and_checksums_match": True,
            "summary": summary, "runs": runs,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", default=runtime_setting("SPARK_MASTER", "local[2]"))
    parser.add_argument("--rows", type=int, default=120_000)
    parser.add_argument("--partitions", type=int, default=12)
    parser.add_argument("--salts", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmarks/skew.json"))
    args = parser.parse_args()
    if args.rows < 10 or min(args.partitions, args.salts) < 2 or args.repetitions < 1:
        parser.error("use at least 10 rows, two partitions and salts, and one repetition")
    report = run_skew(args)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
