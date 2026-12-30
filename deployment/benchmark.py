"""Measure the frozen Spark scoring pipeline under paired replay workloads."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import time
from uuid import uuid4

from deployment.environment import runtime_setting
from deployment.alerts import AlertStore
from deployment.platform_utils import spark_path, spark_child_uri
from deployment.optimization import executor_tasks, grouped_tasks, spark_session
from deployment.replay import replay_records
from deployment.stream import capture_progress, load_scoring_bundle, start_stream, wait_for_count


@dataclass(frozen=True)
class StreamSetting:
    name: str
    trigger_ms: int
    max_files_per_trigger: int
    scan_partition_mib: int


SETTINGS = (
    StreamSetting("baseline", 1000, 1, 16),
    StreamSetting("faster_trigger", 250, 1, 16),
    StreamSetting("more_files", 250, 4, 16),
    StreamSetting("parallel_scan", 250, 4, 4),
)


def percentile(values: list[float], fraction: float) -> float | None:
    """Compute a linear-interpolated sample percentile."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def seconds(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def replay_metrics(publications: list[tuple[tuple[str, ...], str]], predictions: list[dict]) -> dict:
    published = {event_id: seconds(visible_at) for ids, visible_at in publications for event_id in ids}
    committed = {row["event_id"]: seconds(row["committed_at"]) for row in predictions}
    if not published or len(published) != sum(len(ids) for ids, _ in publications):
        raise ValueError("Replay needs unique event IDs and at least one publication.")
    if published.keys() != committed.keys() or len(predictions) != len(committed):
        raise ValueError("The durable prediction IDs differ from the replayed IDs.")
    delays = [(committed[event_id] - published[event_id]) * 1000 for event_id in published]
    if min(delays) < 0:
        raise ValueError("A sink batch timestamp preceded the corresponding file publication.")

    changes = Counter(published.values())
    changes.subtract(committed.values())
    backlog = peak_backlog = 0
    for timestamp in sorted(changes):
        backlog += changes[timestamp]
        peak_backlog = max(backlog, peak_backlog)
    first_publication = min(published.values())
    last_publication = max(published.values())
    last_commit = max(committed.values())
    elapsed = last_commit - first_publication
    if elapsed <= 0:
        raise ValueError("Measured replay duration must be positive.")
    publication_span = last_publication - first_publication
    return {
        "rows": len(published),
        "files": len(publications),
        "latency_p50_ms": percentile(delays, 0.50),
        "latency_p95_ms": percentile(delays, 0.95),
        "sustained_rows_per_second": len(committed) / elapsed,
        "effective_publisher_rows_per_second": (
            (len(published) - len(publications[0][0])) / publication_span if publication_span else None
        ),
        "publish_to_last_commit_seconds": elapsed,
        "peak_backlog_rows": peak_backlog,
        "backlog_after_final_commit_rows": backlog,
        "drain_after_last_publish_ms": (last_commit - last_publication) * 1000,
        "alerts": sum(row["alert_status"] is not None for row in predictions),
    }


def score_signature(rows: list[dict]) -> dict[str, tuple[float, bool]]:
    return {row["event_id"]: (row["probability"], row["alert_status"] is not None) for row in rows}


def same_scores(expected: dict, actual: dict) -> bool:
    return expected.keys() == actual.keys() and all(
        alerts == actual[event_id][1]
        and math.isclose(probability, actual[event_id][0], rel_tol=0, abs_tol=1e-10)
        for event_id, (probability, alerts) in expected.items()
    )


def wait_for_progress(query, store, batch_ids: set[int]) -> list[dict]:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        capture_progress(query, store)
        batches = [batch for batch in store.progress() if batch["batchId"] in batch_ids]
        if {batch["batchId"] for batch in batches} == batch_ids:
            return sorted(batches, key=lambda batch: batch["batchId"])
        time.sleep(0.2)
    raise RuntimeError("Spark query progress did not include every measured sink batch.")


def batch_metrics(batches: list[dict]) -> dict:
    def observed(key: str) -> list[float]:
        return [batch[key] for batch in batches if batch.get(key) is not None]

    duration = [batch["durationMs"]["triggerExecution"] for batch in batches]
    return {
        "batch_count": len(batches),
        "spark_reported_input_rows": sum(batch["numInputRows"] for batch in batches),
        "spark_input_rows_per_second_p50": percentile(observed("inputRowsPerSecond"), 0.50),
        "spark_processed_rows_per_second_p50": percentile(observed("processedRowsPerSecond"), 0.50),
        "batch_duration_p50_ms": percentile(duration, 0.50),
        "batch_duration_p95_ms": percentile(duration, 0.95),
        "batches": [{
            "batch_id": batch["batchId"],
            "rows": batch["numInputRows"],
            "duration_ms": batch["durationMs"]["triggerExecution"],
            "input_rows_per_second": batch.get("inputRowsPerSecond"),
            "processed_rows_per_second": batch.get("processedRowsPerSecond"),
        } for batch in batches],
    }


def run_replay(spark, bundle, measured, warmup, setting, args, repetition, storage_root):
    run_name = f"{setting.name}-{repetition}"
    run_uri = spark_child_uri(storage_root, run_name)
    input_uri = spark_child_uri(run_uri, "input")
    checkpoint_uri = spark_child_uri(run_uri, "checkpoint")
    store = AlertStore(args.output_dir / "state" / storage_root.rsplit("/", 1)[-1] / f"{run_name}.sqlite")
    query_session = spark.newSession()
    query_session.conf.set("spark.sql.files.maxPartitionBytes", str(setting.scan_partition_mib * 1024**2))
    query_session.conf.set("spark.sql.files.openCostInBytes", str(4 * 1024**2))
    query_session.conf.set("spark.sql.files.minPartitionNum", "1")
    query_session.conf.set("spark.sql.streaming.numRecentProgressUpdates", str(max(100, args.records * 4)))
    query = start_stream(
        query_session, bundle, input_uri, checkpoint_uri, store,
        trigger=f"{setting.trigger_ms} milliseconds", max_files_per_trigger=setting.max_files_per_trigger,
    )
    publications = []
    try:
        warmup_run = replay_records(warmup, bundle.input_schema, input_uri, rows_per_file=args.rows_per_file)
        wait_for_count(query, store, warmup_run.rows, timeout_seconds=args.timeout_seconds)
        wait_for_progress(query, store, {row["batch_id"] for row in store.predictions()})
        tracker = spark.sparkContext.statusTracker()
        group = str(query.runId)
        warmup_jobs = set(tracker.getJobIdsForGroup(group))
        before = executor_tasks(spark)

        replay = replay_records(
            measured, bundle.input_schema, input_uri, rows_per_file=args.rows_per_file,
            interval_seconds=args.interval_seconds,
            on_publish=lambda ids, visible_at: publications.append((ids, visible_at)),
        )
        if replay.rows != args.records:
            raise ValueError(f"Expected {args.records} held-out replay records, received {replay.rows}.")
        wait_for_count(query, store, warmup_run.rows + replay.rows, timeout_seconds=args.timeout_seconds)
        measured_ids = {event_id for ids, _ in publications for event_id in ids}
        predictions = [row for row in store.predictions() if row["event_id"] in measured_ids]
        batches = wait_for_progress(query, store, {row["batch_id"] for row in predictions})
        observations = batch_metrics(batches)
        if observations["spark_reported_input_rows"] != replay.rows:
            raise ValueError("Measured Spark batches include rows outside the measured replay.")
        task_summary = grouped_tasks(spark, group, excluded_jobs=warmup_jobs)
        after = executor_tasks(spark)
    finally:
        query.stop()

    return ({
        "setting": asdict(setting), "repetition": repetition,
        "metrics": replay_metrics(publications, predictions), "query_progress": observations,
        "stream_task_summary": task_summary,
        "executor_task_deltas_including_replay": [
            {"executor_id": executor_id, "host_port": data["host_port"],
             "completed_tasks": data["completed_tasks"] - before.get(executor_id, {}).get("completed_tasks", 0)}
            for executor_id, data in after.items()
            if data["completed_tasks"] > before.get(executor_id, {}).get("completed_tasks", 0)
        ],
    }, score_signature(predictions))


def summarize(runs: list[dict]) -> dict:
    summary = {}
    for setting in SETTINGS:
        selected = [run for run in runs if run["setting"]["name"] == setting.name]
        if selected:
            summary[setting.name] = {
                "setting": asdict(setting),
                "repetitions": len(selected),
                **{key: statistics.median(run["metrics"][key] for run in selected) for key in (
                    "latency_p50_ms", "latency_p95_ms", "sustained_rows_per_second",
                    "peak_backlog_rows", "drain_after_last_publish_ms",
                )},
            }
    return summary


def benchmark(args):
    from pyspark.sql import functions as F

    spark = spark_session("Predictive-Maintenance-Streaming-Benchmark", args.master)
    measured = None
    try:
        bundle = load_scoring_bundle(spark, args.model, args.manifest, args.threshold)
        measured = (
            spark.read.parquet(spark_path(args.source)).select("event_id", *bundle.input_schema.fieldNames())
            .orderBy("event_id").limit(args.records).cache()
        )
        if measured.count() != args.records:
            raise ValueError("The source contains fewer records than requested.")
        warmup = measured.orderBy("event_id").limit(args.rows_per_file).withColumn(
            "event_id", F.concat(F.lit("benchmark-warmup-"), F.col("event_id"))
        )
        storage_root = spark_child_uri(args.storage_root, f"replay-{uuid4().hex[:12]}")
        runs = []
        expected = None
        for repetition in range(1, args.repetitions + 1):
            settings = SETTINGS if repetition % 2 else tuple(reversed(SETTINGS))
            for setting in settings:
                result, scores = run_replay(spark, bundle, measured, warmup, setting, args, repetition, storage_root)
                if expected is None:
                    expected = scores
                elif not same_scores(expected, scores):
                    raise ValueError("Benchmark arm changed event coverage, probabilities, or alert decisions.")
                runs.append(result)
                print(f"{setting.name} #{repetition}: {result['metrics']['latency_p95_ms']:.1f} ms p95", flush=True)

        report = {
            "experiment": "frozen model replay on held-out snapshots",
            "model_version": bundle.model_version,
            "alert_threshold": bundle.threshold,
            "spark_version": spark.version,
            "application_id": spark.sparkContext.applicationId,
            "master": spark.sparkContext.master,
            "execution_topology": "single host" if spark.sparkContext.master.startswith(("local", "spark://127.0.0.1")) else "external Spark master",
            "source": args.source,
            "storage_root": storage_root,
            "rows_per_file": args.rows_per_file,
            "target_file_interval_seconds": args.interval_seconds,
            "target_rows_per_second": args.rows_per_file / args.interval_seconds,
            "warmup_rows_per_query": min(args.records, args.rows_per_file),
            "identical_probabilities_and_alert_flags": True,
            "summary": summarize(runs),
            "runs": runs,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "streaming.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        plot(report, args.figure)
        return report
    finally:
        if measured is not None:
            measured.unpersist()
        spark.stop()


def plot(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(report["summary"])
    labels = [name.replace("_", "\n") for name in names]
    positions = range(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), layout="constrained")
    panels = (
        ("latency_p95_ms", "Publish-to-commit p95 (ms)", "#176985"),
        ("sustained_rows_per_second", "Sustained rate (rows/s)", "#377c4b"),
        ("peak_backlog_rows", "Peak backlog (rows)", "#a4552c"),
    )
    for axis, (metric, title, color) in zip(axes, panels):
        medians = [report["summary"][name][metric] for name in names]
        axis.bar(positions, medians, color=color, alpha=0.85, width=0.65)
        for index, name in enumerate(names):
            values = [run["metrics"][metric] for run in report["runs"] if run["setting"]["name"] == name]
            axis.scatter([index] * len(values), values, color="#17222c", s=16, zorder=3)
        axis.set(xticks=list(positions), xticklabels=labels, title=title)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    fig.suptitle("Spark streaming replay performance\nBars are medians and dots are individual runs", fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Held-out Parquet location")
    parser.add_argument("--model", required=True, help="Selected PipelineModel location")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--threshold", type=Path, required=True)
    parser.add_argument("--storage-root", default="artifacts/benchmarks/replay")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmarks"))
    parser.add_argument("--figure", type=Path, default=Path("visualizations/performance_comparison.png"))
    parser.add_argument("--master", default=runtime_setting("SPARK_MASTER", "local[2]"))
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--records", type=int, default=96)
    parser.add_argument("--rows-per-file", type=int, default=12)
    parser.add_argument("--interval-seconds", type=float, default=0.15)
    parser.add_argument("--timeout-seconds", type=float, default=120)
    args = parser.parse_args()
    if min(args.repetitions, args.records, args.rows_per_file, args.interval_seconds, args.timeout_seconds) <= 0:
        parser.error("repetitions, records, file size, interval and timeout must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
