"""Verify split determinism and feature leakage guards against the assigned snapshots."""

import argparse
import json
import math
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.sql import SparkSession, functions as F

from deployment.platform_utils import configure_spark_environment, spark_path

from deployment.features import FEATURE_INPUTS, FEATURE_VECTOR_COL, feature_stages
from deployment.splitting import ASSIGNMENT_FIELDS, SPLIT_NAMES, assign_splits, load_split, summarize_splits


def same_rows(left, right):
    return not left.exceptAll(right).take(1) and not right.exceptAll(left).take(1)


def verify_features(training):
    """Fit on two training folds and check vectors on the third training fold."""
    fold_training = training.where(F.col("fold") != 0)
    allowed = training.where(F.col("fold") == 0).orderBy("event_id").limit(1).select(*FEATURE_INPUTS)
    changed = (
        allowed.withColumn("label", F.lit(1.0))
        .withColumn("TWF", F.lit(1))
        .withColumn("source_udi", F.lit(999999))
        .withColumn("future_label", F.lit(1.0))
    )
    unseen = (
        allowed.withColumn("product_type", F.lit("unseen"))
        .withColumn("torque_nm", F.lit(None).cast("double"))
    )

    results = {}
    for feature_set, scale in (("raw", False), ("engineered", False), ("engineered", True)):
        pipeline = Pipeline(stages=feature_stages(feature_set, scale=scale)).fit(fold_training)
        observed = pipeline.transform(allowed).first()
        injected = pipeline.transform(changed).select(FEATURE_VECTOR_COL).first()[0]
        if list(observed[FEATURE_VECTOR_COL]) != list(injected):
            raise AssertionError("Out-of-contract columns changed the feature vector")
        null_vector = pipeline.transform(unseen).select(FEATURE_VECTOR_COL).first()[0]
        if not all(math.isfinite(value) for value in null_vector):
            raise AssertionError("Snapshot preprocessing produced a non-finite feature")

        name = f"{feature_set}_scaled" if scale else feature_set
        results[name] = {"vector_size": len(injected), "label_free_match": True}
        if feature_set == "engineered":
            expected = (
                observed.process_temperature_k - observed.air_temperature_k,
                observed.torque_nm * observed.rotational_speed_rpm * 2 * math.pi / 60,
                observed.torque_nm * observed.tool_wear_min,
            )
            actual = (
                observed.temperature_difference_k, observed.mechanical_power_w, observed.torque_wear_nm_min,
            )
            if not all(math.isclose(left, right, rel_tol=1e-12) for left, right in zip(actual, expected)):
                raise AssertionError("Engineered formulas differ from their definitions")
    if results["engineered"]["vector_size"] != results["raw"]["vector_size"] + 3:
        raise AssertionError("The engineered vector must add exactly three features to raw")
    return results


def verify(spark, clean, root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    reference = spark.read.parquet(spark_path(root / "assignments")).select(*ASSIGNMENT_FIELDS)
    regenerated = assign_splits(
        spark.read.parquet(spark_path(clean)).repartition(7), seed=manifest["seed"], num_folds=manifest["num_folds"],
    ).select(*ASSIGNMENT_FIELDS).persist()
    try:
        if not same_rows(reference, regenerated):
            raise AssertionError("Split assignments changed after repartitioning")
    finally:
        regenerated.unpersist()

    if summarize_splits(reference, seed=manifest["seed"], num_folds=manifest["num_folds"]) != manifest:
        raise AssertionError("Recorded class manifest differs from assignment Parquet")
    partitions = []
    for name in SPLIT_NAMES:
        partition = load_split(spark, root, name).select(*ASSIGNMENT_FIELDS)
        if partition.where(F.col("split") != name).take(1):
            raise AssertionError(f"Incorrect rows found under {name}")
        partitions.append(partition)
    published = partitions[0].unionByName(partitions[1]).unionByName(partitions[2])
    if not same_rows(reference, published):
        raise AssertionError("Published splits do not match the assignment manifest")
    if published.groupBy("event_id").count().where(F.col("count") != 1).take(1):
        raise AssertionError("An event ID appears more than once across the split partitions")

    return {
        "spark_version": spark.version,
        "assigned_rows": sum(item["rows"] for item in manifest["splits"].values()),
        "identical_assignment_after_repartition": True,
        "disjoint_partition_event_ids": True,
        "manifest_matches_split_parquet": True,
        "feature_checks": verify_features(load_split(spark, root, "train")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", required=True)
    parser.add_argument("--splits", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_spark_environment()
    spark = (
        SparkSession.builder.master("local[2]").appName("PredictiveMaintenanceSnapshotSplitVerification")
        .config("spark.sql.shuffle.partitions", 4).getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        result = verify(spark, args.clean, args.splits)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
