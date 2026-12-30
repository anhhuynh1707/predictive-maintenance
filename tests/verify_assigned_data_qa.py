"""Compare the assigned CSV, storage copies, and split memberships independently."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from pyspark.sql import SparkSession

from deployment.platform_utils import configure_spark_environment, spark_child_uri, spark_path


SOURCE_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
ASSIGNED_FIELDS = (
    ("source_udi", "int", "UDI", int),
    ("product_id", "string", "Product ID", str),
    ("label", "double", "Machine failure", float),
    ("product_type", "string", "Type", str),
    ("air_temperature_k", "double", "Air temperature [K]", float),
    ("process_temperature_k", "double", "Process temperature [K]", float),
    ("rotational_speed_rpm", "int", "Rotational speed [rpm]", int),
    ("torque_nm", "double", "Torque [Nm]", float),
    ("tool_wear_min", "int", "Tool wear [min]", int),
)
CLEAN_TYPES = {"event_id": "string", **{name: dtype for name, dtype, _, _ in ASSIGNED_FIELDS}}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_original(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA256, "Source checksum differs")
    with path.open(encoding="utf-8-sig", newline="") as file:
        records = {}
        label_counts = Counter()
        disagreements = Counter()
        product_ids = set()
        for row in csv.DictReader(file):
            udi = row["UDI"]
            product_id = row["Product ID"]
            event_id = f"kaggle-v4:{udi}"
            require(event_id not in records, "Duplicate source UDI")
            require(product_id not in product_ids, "Product ID unexpectedly recurs in source")
            product_ids.add(product_id)
            records[event_id] = tuple(convert(row[source]) for _, _, source, convert in ASSIGNED_FIELDS)
            label = int(row["Machine failure"])
            mode = int(any(int(row[name]) for name in ("TWF", "HDF", "PWF", "OSF", "RNF")))
            label_counts[label] += 1
            if label != mode:
                disagreements[(label, mode)] += 1
    require(label_counts == {0: 9661, 1: 339}, "Assigned class totals differ")
    require(disagreements == {(0, 1): 18, (1, 0): 9}, "Failure-mode disagreement count differs")
    return records


def verify_rows(dataframe, expected, *, split=None, seen=None):
    expected_types = CLEAN_TYPES if split is None else {**CLEAN_TYPES, "split": "string", "fold": "int"}
    require(dict(dataframe.dtypes) == expected_types, f"Unexpected schema in {split or 'clean Parquet'}")
    fields = [name for name, _, _, _ in ASSIGNED_FIELDS]
    seen = set() if seen is None else seen
    counts = Counter()
    labels = Counter()
    for row in dataframe.toLocalIterator():
        event_id = row.event_id
        require(event_id not in seen, f"Duplicate event across rows or splits: {event_id}")
        seen.add(event_id)
        require(expected.get(event_id) == tuple(row[name] for name in fields), f"Record differs: {event_id}")
        if split:
            require(row.split == split, f"Incorrect split marker: {event_id}")
            valid_fold = row.fold in (0, 1, 2) if split == "train" else row.fold is None
            require(valid_fold, f"Invalid train-only fold assignment: {event_id}")
            counts[(row.fold, int(row.label))] += 1
        labels[int(row.label)] += 1
    return seen, labels, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--local", required=True)
    parser.add_argument("--hdfs", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    expected = read_original(args.raw)
    configure_spark_environment()
    spark = (
        SparkSession.builder.master("local[1]").appName("PredictiveMaintenanceIndependentAssignedDataQA")
        .config("spark.sql.shuffle.partitions", "2").getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        for path in (args.local, args.hdfs):
            seen, _, _ = verify_rows(spark.read.parquet(spark_path(path)), expected)
            require(seen == set(expected), f"Incomplete verified rows: {path}")

        fold_counts = ({0: 2255, 1: 79}, {0: 2254, 1: 79}, {0: 2254, 1: 79})
        split_label_counts = {"train": {0: 6763, 1: 237}, "validation": {0: 1449, 1: 51}, "test": {0: 1449, 1: 51}}
        seen = set()
        for split, expected_labels in split_label_counts.items():
            _, labels, counts = verify_rows(
                spark.read.parquet(spark_child_uri(args.splits, split)), expected, split=split, seen=seen,
            )
            require(labels == expected_labels, f"Class counts differ for {split}")
            if split == "train":
                actual = tuple({label: counts[(fold, label)] for label in (0, 1)} for fold in range(3))
                require(actual == fold_counts, "Train fold class counts differ")
        require(seen == set(expected), "Splits omit source rows")

        evidence = {
            "source_sha256": SOURCE_SHA256,
            "spark_version": spark.version,
            "raw_rows": len(expected),
            "local_rows_matched_all_csv_fields": len(expected),
            "hdfs_rows_matched_all_csv_fields": len(expected),
            "disjoint_split_rows_matched_all_csv_fields": len(seen),
            "split_label_counts": split_label_counts,
            "train_fold_label_counts": fold_counts,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(evidence, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
