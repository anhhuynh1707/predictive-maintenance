"""Produce reproducible stratified snapshot splits and train-only cross-validation folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark.sql import DataFrame, SparkSession, Window, functions as F

from deployment.platform_utils import configure_spark_environment, spark_child_uri, spark_path


SPLIT_NAMES = ("train", "validation", "test")
SPLIT_RATIOS = (0.70, 0.15, 0.15)
DEFAULT_SEED = 42
DEFAULT_NUM_FOLDS = 3
ASSIGNMENT_FIELDS = ("event_id", "label", "split", "fold")


def assign_splits(
    records: DataFrame, *, seed: int = DEFAULT_SEED, num_folds: int = DEFAULT_NUM_FOLDS,
) -> DataFrame:
    """Rank each label by seeded event-ID hash and allocate 70/15/15 without resampling."""
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    if not {"event_id", "label"}.issubset(records.columns):
        raise ValueError("Snapshot splits require event_id and label")
    if {"split", "fold", "_split_rank"}.intersection(records.columns):
        raise ValueError("Use unassigned snapshots with no split, fold, or _split_rank columns")

    counts = records.agg(
        F.count("*").alias("rows"),
        F.countDistinct("event_id").alias("distinct_ids"),
        F.count(F.when(F.length(F.trim("event_id")) == 0, 1)).alias("blank_ids"),
        F.count(F.when(F.col("label") == 0, 1)).alias("negatives"),
        F.count(F.when(F.col("label") == 1, 1)).alias("positives"),
    ).first()
    if counts.rows != counts.distinct_ids or counts.blank_ids:
        raise ValueError("Splits require unique, nonblank event IDs")
    if counts.rows != counts.negatives + counts.positives:
        raise ValueError("Snapshot labels must be binary and non-null")

    cutoffs = []
    for class_size in (counts.negatives, counts.positives):
        train_end = (70 * class_size + 50) // 100
        validation_end = (85 * class_size + 50) // 100
        if min(validation_end - train_end, class_size - validation_end) < 1 or train_end < num_folds:
            raise ValueError("Each class must support all three splits and every train fold")
        cutoffs.append((train_end, validation_end))

    order = Window.partitionBy("label").orderBy(
        F.xxhash64(F.col("event_id"), F.lit(seed)), F.col("event_id"),
    )
    train_end = F.when(F.col("label") == 0, cutoffs[0][0]).otherwise(cutoffs[1][0])
    validation_end = F.when(F.col("label") == 0, cutoffs[0][1]).otherwise(cutoffs[1][1])
    ranked = records.withColumn("_split_rank", F.row_number().over(order))
    rank = F.col("_split_rank")
    return (
        ranked.withColumn(
            "split",
            F.when(rank <= train_end, "train")
            .when(rank <= validation_end, "validation")
            .otherwise("test"),
        )
        .withColumn("fold", F.when(F.col("split") == "train", F.pmod(rank - 1, F.lit(num_folds))))
        .drop("_split_rank")
    )


def summarize_splits(assigned: DataFrame, *, seed: int, num_folds: int) -> dict:
    """Validate class support and describe every holdout partition and train fold."""
    split_counts = {name: [0, 0] for name in SPLIT_NAMES}
    fold_counts = {number: [0, 0] for number in range(num_folds)}
    for row in assigned.groupBy("split", "fold", "label").count().collect():
        if row.split not in split_counts or row.label not in (0, 1):
            raise ValueError("Unrecognized split or label in the assignment manifest")
        label = int(row.label)
        split_counts[row.split][label] += row["count"]
        if row.split == "train":
            if row.fold not in fold_counts:
                raise ValueError("A training row has an invalid fold")
            fold_counts[row.fold][label] += row["count"]
        elif row.fold is not None:
            raise ValueError("Fold assignments must be absent from validation and test")

    def counts_summary(counts):
        negative, positive = counts
        if min(counts) < 1:
            raise ValueError("Every split and train fold must contain both labels")
        return {
            "rows": negative + positive,
            "non_failure": negative,
            "failure": positive,
            "failure_prevalence": positive / (negative + positive),
        }

    return {
        "seed": seed,
        "num_folds": num_folds,
        "split_ratios": dict(zip(SPLIT_NAMES, SPLIT_RATIOS)),
        "assignments": "assignments",
        "splits": {name: counts_summary(counts) for name, counts in split_counts.items()},
        "train_folds": {str(number): counts_summary(counts) for number, counts in fold_counts.items()},
    }


def load_split(spark: SparkSession, split_root: str | Path, name: str) -> DataFrame:
    """Read a single partition without opening the other split Parquet data."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"Expected one of {SPLIT_NAMES}, got {name!r}")
    return spark.read.parquet(spark_child_uri(split_root, name))


def write_splits(
    records: DataFrame,
    split_root: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    num_folds: int = DEFAULT_NUM_FOLDS,
) -> dict:
    """Write immutable local split artifacts and promote only after all outputs succeed."""
    destination = Path(split_root).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new split artifact directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    assigned = assign_splits(records, seed=seed, num_folds=num_folds).persist()
    try:
        manifest = summarize_splits(assigned, seed=seed, num_folds=num_folds)
        with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
            staging = Path(temporary) / destination.name
            staging.mkdir()
            for name in SPLIT_NAMES:
                assigned.where(F.col("split") == name).write.parquet(spark_path(staging / name))
            assigned.select(*ASSIGNMENT_FIELDS).write.parquet(spark_path(staging / "assignments"))
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            staging.rename(destination)
    finally:
        assigned.unpersist()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", required=True, help="Path or HDFS URI to cleaned snapshot Parquet")
    parser.add_argument("--output", default="artifacts/splits", help="New local split artifact directory")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-folds", type=int, default=DEFAULT_NUM_FOLDS)
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()

    configure_spark_environment()
    spark = (
        SparkSession.builder.master(args.master).appName("PredictiveMaintenanceSnapshotSplitting")
        .config("spark.sql.shuffle.partitions", 4).config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        manifest = write_splits(
            spark.read.parquet(spark_path(args.clean)), args.output, seed=args.seed, num_folds=args.num_folds,
        )
        print(json.dumps(manifest, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
