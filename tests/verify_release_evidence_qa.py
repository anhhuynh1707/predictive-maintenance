"""Cross-check released metrics, threshold, and benchmark databases independently."""

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean, median, stdev


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(observed, expected):
    assert math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12), (observed, expected)


def prediction_rows(database):
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        return connection.execute(
            "SELECT event_id, model_version, probability, threshold, alert_status FROM predictions"
        ).fetchall()


def check_metrics(project):
    root = project / "artifacts"
    policy_path = root / "evaluation/threshold.json"
    policy = read_json(policy_path)
    evaluation = read_json(root / "evaluation/evaluation.json")
    registry = root / "validation/assigned-v4/registry.json"
    assert file_hash(registry) == policy["registry_sha256"]
    assert file_hash(policy_path) == evaluation["threshold_policy_sha256"]
    assert (policy["candidate_id"], policy["model_version"], policy["threshold"]) == (
        evaluation["selected_candidate"], evaluation["model_version"], evaluation["threshold"]
    )
    assert policy["comparison"] == evaluation["threshold_comparison"] == ">="
    candidates = {entry["candidate_id"]: entry for entry in read_json(registry)["candidates"]}
    assert set(candidates) == set(policy["cross_validation"])
    assert len(candidates) == 10 and len(policy["family_candidates"]) == 5
    for cv in policy["cross_validation"].values():
        folds = cv["folds"]
        assert [fold["rows"] for fold in folds] == [2334, 2333, 2333]
        assert [fold["positive"] for fold in folds] == [79, 79, 79]
        scores = [fold["pr_auc"] for fold in folds]
        near(cv["mean_pr_auc"], mean(scores))
        near(cv["sd_pr_auc"], stdev(scores))
    for family, candidate in policy["family_candidates"].items():
        eligible = [cv for cv in policy["cross_validation"].values() if cv["family"] == family]
        winner = min(eligible, key=lambda cv: (-cv["mean_pr_auc"], cv["candidate_id"]))
        assert winner["candidate_id"] == candidate
        validation = policy["validation"][candidate]
        valid = [
            point for point in validation["threshold_curve"]
            if point["false_positive_rate"] <= policy["max_false_positive_rate"]
        ]
        selected = max(valid, key=lambda point: (point["recall"], point["precision"], point["threshold"]))
        near(validation["threshold"], selected["threshold"])

        result = evaluation["test"][candidate]
        near(result["threshold"], validation["threshold"])
        (tn, fp), (fn, tp) = result["confusion_matrix"]
        assert tn + fp == 1449 and fn + tp == 51 and result["rows"] == 1500
        near(result["precision"], tp / (tp + fp) if tp + fp else 0)
        near(result["recall"], tp / (tp + fn))
        near(result["accuracy"], (tn + tp) / 1500)
        near(result["f1"], 2 * tp / (2 * tp + fp + fn))
        near(result["false_positive_rate"], fp / 1449)
    chosen = max(
        (row for row in policy["validation"].values() if row["model_version"]),
        key=lambda item: item["pr_auc"],
    )
    assert chosen["model_version"] == policy["model_version"]
    return evaluation


def check_stream(project, evaluation):
    root = project / "artifacts"
    replay = read_json(root / "verification/release_stream.json")
    assert replay["storage"] == "HDFS"
    assert replay["same_checkpoint_query_identity"] and replay["acknowledgement_preserved_after_duplicate"]
    for key in ("model_version", "threshold", "threshold_policy_sha256"):
        assert replay[key] == evaluation[key]
    predictions = prediction_rows(project / "runtime/frozen-release-v1/predictions.sqlite")
    assert len(predictions) == len({row[0] for row in predictions}) == 1500
    assert all(row[1] == replay["model_version"] and row[3] == replay["threshold"] for row in predictions)
    assert all((row[2] >= row[3]) == (row[4] is not None) for row in predictions)
    alerts = [row for row in predictions if row[4]]
    matrix = evaluation["test"][evaluation["selected_candidate"]]["confusion_matrix"]
    assert len(alerts) == matrix[0][1] + matrix[1][1] == replay["sink"]["alerts"]
    assert sum(row[4] == "acknowledged" for row in alerts) == 1
    assert replay["processed_input_rows_including_duplicate"] == len(predictions) + 1
    return len(alerts)


def check_benchmarks(project, evaluation):
    root = project / "artifacts/benchmarks"
    benchmark = read_json(root / "streaming.json")
    assert benchmark["execution_topology"] == "single host"
    assert benchmark["model_version"] == evaluation["model_version"]
    assert benchmark["alert_threshold"] == evaluation["threshold"]
    database_dir = root / "state" / benchmark["storage_root"].rsplit("/", 1)[-1]
    comparator = None
    executor_ids = set()
    for name, summary in benchmark["summary"].items():
        runs = [row for row in benchmark["runs"] if row["setting"]["name"] == name]
        assert len(runs) == summary["repetitions"] == 2
        for metric in ("latency_p50_ms", "latency_p95_ms", "sustained_rows_per_second", "peak_backlog_rows"):
            near(summary[metric], median(row["metrics"][metric] for row in runs))
        for run in runs:
            rows = prediction_rows(database_dir / f"{name}-{run['repetition']}.sqlite")
            measured = sorted(row for row in rows if not row[0].startswith("benchmark-warmup-"))
            assert len(measured) == run["metrics"]["rows"] == run["query_progress"]["spark_reported_input_rows"]
            assert run["metrics"]["backlog_after_final_commit_rows"] == 0
            executor_ids.update(run["stream_task_summary"]["executor_completed_tasks"])
            signature = [(event, model, probability, threshold, status is not None)
                         for event, model, probability, threshold, status in measured]
            if comparator is None:
                comparator = signature
            assert signature == comparator
    assert executor_ids == {"0", "1"}
    skew = read_json(root / "skew.json")
    for name, summary in skew["summary"].items():
        runs = [row for row in skew["runs"] if row["strategy"] == name]
        assert len(runs) == skew["repetitions"] == 3
        assert all(sum(row["rows_per_join_partition"]) == skew["rows"] for row in runs)
        near(summary["median_largest_partition_share"], median(row["largest_partition_share"] for row in runs))
    assert len({(run["output_rows"], run["output_value_sum"]) for run in skew["runs"]}) == 1
    return len(benchmark["runs"]), len(skew["runs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    evaluation = check_metrics(args.project)
    alerts = check_stream(args.project, evaluation)
    streaming_runs, skew_runs = check_benchmarks(args.project, evaluation)
    print(f"Five model families and frozen policy verified. {alerts} alerts reconcile with holdout.")
    print(f"Verified {streaming_runs} benchmark databases and {skew_runs} skew run summaries.")


if __name__ == "__main__":
    main()
