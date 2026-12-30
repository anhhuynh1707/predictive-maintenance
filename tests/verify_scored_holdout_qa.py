"""Recompute recorded Spark score metrics from the prediction Parquet artifacts."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
import math
from pathlib import Path

from pyspark.sql import SparkSession

from deployment.platform_utils import configure_spark_environment, spark_path


def areas(rows):
    positives = sum(label for _, label in rows)
    negatives = len(rows) - positives
    tp = fp = concordant = 0
    precision_area = 0.0
    for _, tied in groupby(sorted(rows, reverse=True), key=lambda pair: pair[0]):
        labels = [label for _, label in tied]
        added_tp = sum(labels)
        added_fp = len(labels) - added_tp
        concordant += added_fp * (tp + added_tp / 2)
        tp += added_tp
        fp += added_fp
        precision_area += (added_tp / positives) * tp / (tp + fp)
    return precision_area, concordant / (positives * negatives)


def near(observed, expected):
    assert math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12), (observed, expected)


def audit(spark, root):
    evaluation = json.loads((root / "evaluation/evaluation.json").read_text())
    frozen = json.loads((root / "evaluation/threshold.json").read_text())
    memberships = defaultdict(dict)
    for row in spark.read.parquet(spark_path(root / "splits/assignments")).toLocalIterator():
        assert row.event_id not in memberships[row.split]
        memberships[row.split][row.event_id] = (int(row.label), row.fold)
    for split in ("train", "validation"):
        assert set(memberships[split]) == set(frozen["development_event_ids"][split])

    oof = defaultdict(dict)
    for row in spark.read.parquet(spark_path(root / "validation/assigned-v4/oof")).toLocalIterator():
        bucket = oof[(row.candidate_id, row.fold)]
        assert row.event_id not in bucket
        assert memberships["train"][row.event_id] == (int(row.label), row.fold)
        bucket[row.event_id] = (row.probability, int(row.label))
    for candidate, cv in evaluation["cross_validation"].items():
        for fold in cv["folds"]:
            actual = oof[(candidate, fold["fold"])]
            assert len(actual) == fold["rows"]
            near(areas(list(actual.values()))[0], fold["pr_auc"])

    scores = defaultdict(dict)
    for row in spark.read.parquet(spark_path(root / "evaluation/test_predictions")).toLocalIterator():
        bucket = scores[row.candidate_id]
        assert row.event_id not in bucket
        assert memberships["test"][row.event_id] == (int(row.label), None)
        bucket[row.event_id] = (row.probability, int(row.label))
    assert scores.keys() == evaluation["test"].keys()
    for candidate, result in evaluation["test"].items():
        events = scores[candidate]
        assert events.keys() == memberships["test"].keys()
        sequence = list(events.values())
        average_precision, roc_auc = areas(sequence)
        near(average_precision, result["pr_auc"])
        near(roc_auc, result["roc_auc"])
        matrix = Counter((label, int(probability >= result["threshold"])) for probability, label in sequence)
        assert [[matrix[actual, prediction] for prediction in (0, 1)] for actual in (0, 1)] == result["confusion_matrix"]
    print(f"Recomputed {len(oof)} fold AP values and {len(scores)} full holdout model metric sets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    configure_spark_environment()
    spark = (SparkSession.builder.master("local[1]").appName("IndependentReleaseMetricQA")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        audit(spark, args.project / "artifacts")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
