"""Audit the frozen release and quantify workload at its existing alert cutoff."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import platform
import random
import sqlite3
import subprocess
import sys
from typing import Iterable, Mapping

from deployment.parquet_rows import read_local_parquet_rows


DATASET_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
RELEASE_MODEL = "assigned-v4-gradient-boosted-trees-weighted"
RELEASE_THRESHOLD = 0.6535234482646377
RELEASE_CANDIDATE = "gradient-boosted-trees-weighted"
# Canonical hashes of the selected historical candidate, independent of Parquet
# layout, encoding, filenames, and row ordering. Same encoding as T6.
RELEASE_SCORE_SHA256 = {
    "validation": "c2eb398c081215bb6321bb888a138102d020fdafc1149746d582ef371145689e",
    "historical_holdout": "4f0d09779cb0c3b45f86bc309312c53a2573523a448c79d1894e582a54c86819",
}
RELEASE_COMMIT = "195cdb711c41b223c72cb399ae1647a7b1542769"
FPR_BUDGET = 0.05
Z95 = 1.959963984540054
SCORE_TOLERANCE = 1e-10


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_raw_labels(path: Path) -> dict[str, int]:
    """Verify the assigned dataset version and derive its actual source labels."""
    actual_sha256 = sha256_file(path)
    if actual_sha256 != DATASET_SHA256:
        raise ValueError(f"Unexpected assigned CSV SHA-256: {actual_sha256}")
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            event_id = f"kaggle-v4:{int(row['UDI'])}"
            label = int(row["Machine failure"])
            if event_id in labels or label not in (0, 1):
                raise ValueError(f"Duplicate event ID or invalid label: {event_id}")
            labels[event_id] = label
    return labels


def wilson_interval(successes: int, trials: int) -> list[float] | None:
    """Approximate 95% Wilson binomial sampling interval, conditional on the cutoff."""
    if not 0 <= successes <= trials:
        raise ValueError("Expected 0 <= successes <= trials")
    if not trials:
        return None
    rate = successes / trials
    z2 = Z95 ** 2
    denominator = 1 + z2 / trials
    center = (rate + z2 / (2 * trials)) / denominator
    radius = Z95 * math.sqrt(rate * (1 - rate) / trials + z2 / (4 * trials ** 2)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def precision_recall(scores: Iterable[tuple[int, float]]) -> tuple[list[float], list[float], float]:
    """Independently compute AP from inclusive, tied-score threshold groups."""
    rows = sorted(scores, key=lambda row: row[1], reverse=True)
    if any(label not in (0, 1) or not math.isfinite(score) or not 0 <= score <= 1 for label, score in rows):
        raise ValueError("Expected binary labels and finite failure scores in [0, 1]")
    positives = sum(label for label, _ in rows)
    if not 0 < positives < len(rows):
        raise ValueError("A workload cohort must contain both classes")
    recalls, precisions = [0.0], [1.0]
    tp = fp = 0
    terms = []
    for _, tied in groupby(rows, key=lambda row: row[1]):
        labels = [label for label, _ in tied]
        increment = sum(labels)
        tp += increment
        fp += len(labels) - increment
        recalls.append(tp / positives)
        precisions.append(tp / (tp + fp))
        terms.append(increment / positives * precisions[-1])
    return recalls, precisions, math.fsum(terms)


def _percentile(values: list[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    index = math.floor(position)
    remainder = position - index
    return values[index] * (1 - remainder) + values[min(index + 1, len(values) - 1)] * remainder


def bootstrap_ap_interval(
    observations: list[tuple[int, float]], *, repetitions: int, seed: int,
) -> list[float] | None:
    """Stratified percentile AP interval with observed class prevalence fixed."""
    if repetitions < 0:
        raise ValueError("Bootstrap repetitions must be nonnegative")
    if not repetitions:
        return None
    rng = random.Random(seed)
    positive = [row for row in observations if row[0] == 1]
    negative = [row for row in observations if row[0] == 0]
    if not positive or not negative:
        raise ValueError("Bootstrap requires both classes")
    resamples = sorted(
        precision_recall(rng.choices(positive, k=len(positive)) + rng.choices(negative, k=len(negative)))[2]
        for _ in range(repetitions)
    )
    return [_percentile(resamples, 0.025), _percentile(resamples, 0.975)]


def summarize_scores(
    scores: Iterable[tuple[int, float]], threshold: float, *, bootstrap: int = 0, seed: int = 42,
) -> dict:
    """Evaluate a *supplied, frozen* cutoff; never optimize using the test cohort."""
    rows = list(scores)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The frozen cutoff must be finite and between 0 and 1")
    _, _, ap = precision_recall(rows)
    counts = Counter((label, int(score >= threshold)) for label, score in rows)
    tn, fp = counts[0, 0], counts[0, 1]
    fn, tp = counts[1, 0], counts[1, 1]
    precision = tp / (tp + fp) if tp + fp else 0.0
    interval = wilson_interval(fp, len(rows))
    return {
        "rows": len(rows), "failure": tp + fn, "non_failure": tn + fp,
        "threshold": threshold, "comparison": ">=", "average_precision": ap,
        "precision": precision, "recall": tp / (tp + fn), "false_positive_rate": fp / (tn + fp),
        "accuracy": (tn + tp) / len(rows),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "confusion_matrix": [[tn, fp], [fn, tp]], "true_negatives": tn,
        "false_alerts": fp, "missed_failures": fn, "detections": tp,
        "false_alerts_per_1000_records": 1000 * fp / len(rows),
        "alerts_per_1000_records": 1000 * (tp + fp) / len(rows),
        "conditional_95_percent_intervals": {
            "precision_wilson": wilson_interval(tp, tp + fp),
            "recall_wilson": wilson_interval(tp, tp + fn),
            "fpr_wilson": wilson_interval(fp, fp + tn),
            "false_alerts_per_1000_wilson": [value * 1000 for value in interval] if interval else None,
            "average_precision_stratified_bootstrap": bootstrap_ap_interval(
                rows, repetitions=bootstrap, seed=seed,
            ),
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _id_digest(ids: Iterable[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()


def verify_membership(
    assignment_rows: Iterable[Mapping], labels: Mapping[str, int], policy: Mapping, manifest: Mapping,
) -> dict[str, set[str]]:
    """Reconcile all assigned event IDs and labels against CSV and frozen policy."""
    splits = {name: set() for name in ("train", "validation", "test")}
    seen = set()
    fold_counts = Counter()
    for row in assignment_rows:
        event_id, split, fold = row["event_id"], row["split"], row["fold"]
        _require(event_id in labels and row["label"] == labels[event_id], f"Unknown or relabeled event: {event_id}")
        _require(split in splits and event_id not in seen, f"Invalid split or repeated assignment: {event_id}")
        if split == "train":
            _require(isinstance(fold, int) and 0 <= fold < manifest["num_folds"], f"Invalid train fold: {event_id}")
            fold_counts[fold, int(row["label"])] += 1
        else:
            _require(fold is None, f"{split} must not have CV folds: {event_id}")
        seen.add(event_id)
        splits[split].add(event_id)
    _require(seen == labels.keys(), "Split assignments do not cover the assigned source IDs")
    for name, ids in splits.items():
        positives = sum(labels[event_id] for event_id in ids)
        recorded = manifest["splits"][name]
        _require((len(ids), positives, len(ids) - positives) ==
                 (recorded["rows"], recorded["failure"], recorded["non_failure"]),
                 f"{name} counts differ from the immutable manifest")
        if name in ("train", "validation"):
            frozen_ids = policy["development_event_ids"][name]
            _require(len(frozen_ids) == len(set(frozen_ids)) and set(frozen_ids) == ids,
                     f"{name} membership differs from the frozen policy")
    for fold, record in manifest["train_folds"].items():
        _require((fold_counts[int(fold), 0], fold_counts[int(fold), 1]) ==
                 (record["non_failure"], record["failure"]), f"Fold {fold} counts differ")
    return splits


def _candidate_scores(
    rows: Iterable[Mapping], candidate_id: str, ids: set[str], labels: Mapping[str, int],
) -> dict[str, float]:
    selected = {}
    for row in rows:
        if row["candidate_id"] != candidate_id:
            continue
        event_id = row["event_id"]
        _require(event_id in ids and labels[event_id] == row["label"], f"Unexpected score membership/label: {event_id}")
        _require(event_id not in selected, f"Duplicate score for event: {event_id}")
        score = row["probability"]
        _require(math.isfinite(score) and 0 <= score <= 1, f"Invalid score: {event_id}")
        selected[event_id] = score
    _require(selected.keys() == ids, f"{candidate_id} scores lack full cohort coverage")
    return selected


def score_content_digest(scores: Mapping[str, float], labels: Mapping[str, int]) -> str:
    """Hash sorted [event_id, label, exact binary64 score.hex()] triples."""
    canonical = [(event_id, int(labels[event_id]), float(scores[event_id]).hex())
                 for event_id in sorted(scores)]
    return hashlib.sha256(json.dumps(canonical, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _compare_recorded_metrics(observed: Mapping, published: Mapping) -> None:
    _require(observed["confusion_matrix"] == published["confusion_matrix"], "Recalculated confusion matrix differs")
    for observed_key, published_key in (
        ("average_precision", "pr_auc"), ("precision", "precision"), ("recall", "recall"),
        ("false_positive_rate", "false_positive_rate"), ("threshold", "threshold"), ("accuracy", "accuracy"),
        ("f1", "f1"),
    ):
        _require(math.isclose(observed[observed_key], published[published_key], rel_tol=1e-12, abs_tol=1e-12),
                 f"Recalculated {observed_key} differs from the release record")


def verify_sqlite(
    path: Path, model: str, cutoff: float, expected: Mapping[str, float],
) -> dict:
    """Independently reconcile the frozen streaming sink to actual batch scores."""
    found = {}
    max_delta = 0.0
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        for event_id, score, threshold, status in connection.execute(
            "SELECT event_id, probability, threshold, alert_status FROM predictions WHERE model_version = ?",
            (model,),
        ):
            _require(event_id in expected and event_id not in found, f"Unknown or duplicate streamed event: {event_id}")
            _require(isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1,
                     f"Invalid streamed score: {event_id}")
            _require(threshold == cutoff and (status in ("open", "acknowledged")) == (score >= cutoff),
                     f"Inconsistent stored policy/alert: {event_id}")
            _require((score >= cutoff) == (expected[event_id] >= cutoff),
                     f"Different batch/stream alert decision: {event_id}")
            max_delta = max(max_delta, abs(score - expected[event_id]))
            found[event_id] = score
    _require(found.keys() == expected.keys() and max_delta <= SCORE_TOLERANCE,
             "Published SQLite test scores differ from the complete batch holdout")
    return {"rows": len(found), "max_absolute_score_delta": max_delta, "tolerance": SCORE_TOLERANCE,
            "every_alert_decision_matches_batch": True}


def _plot_pr(path: Path, cohorts: Mapping[str, list[tuple[int, float]]], summaries: Mapping, scope: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(8, 5.2))
    for name, rows in cohorts.items():
        recall, precision, ap = precision_recall(rows)
        line = axes.step(recall, precision, where="pre", label=f"{name}: AP {ap:.3f}")[0]
        result = summaries[name]
        axes.scatter(result["recall"], result["precision"], color=line.get_color(), zorder=4,
                     label=f"{name} frozen cutoff")
    prevalence = summaries["validation"]["failure"] / summaries["validation"]["rows"]
    axes.axhline(prevalence, label=f"Validation prevalence {prevalence:.1%}", color="gray", linestyle="--")
    axes.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
             title=f"{scope} — validation vs historical holdout")
    axes.grid(alpha=.25)
    axes.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_confusion(path: Path, summaries: Mapping) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9, 4.4), constrained_layout=True)
    largest = max(
        count for result in summaries.values() for row in result["confusion_matrix"] for count in row
    )
    for axis, (name, result) in zip(axes, summaries.items()):
        matrix = result["confusion_matrix"]
        heatmap = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=largest)
        for actual, values in enumerate(matrix):
            for predicted, count in enumerate(values):
                axis.text(predicted, actual, str(count), ha="center", va="center",
                          color="white" if count > largest / 2 else "black", fontsize=13)
        axis.set(xticks=[0, 1], xticklabels=["No alert", "Alert"], yticks=[0, 1],
                 yticklabels=["Non-failure", "Failure"], title=name.replace("_", " ").title(),
                 xlabel="Predicted", ylabel="Actual")
    figure.colorbar(heatmap, ax=axes, shrink=0.74, label="Records")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _table(path: Path, summaries: Mapping) -> None:
    fields = ("rows", "average_precision", "precision", "recall", "false_positive_rate", "detections",
              "missed_failures", "false_alerts", "true_negatives", "false_alerts_per_1000_records")
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=("cohort", "threshold", *fields))
        writer.writeheader()
        for name, result in summaries.items():
            writer.writerow({"cohort": name, "threshold": result["threshold"],
                             **{field: result[field] for field in fields}})


def _working_commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def audit_release(
    raw: Path, artifacts: Path, output: Path, *, sqlite: Path | None = None,
    bootstrap: int = 1000, seed: int = 42, allow_reproduced_policy: bool = False,
    run_id: str = "assigned-v4",
) -> dict:
    """Audit persisted scores (not a model retraining or Spark execution)."""
    _require(not output.exists(), f"Choose a new evidence directory: {output}")
    policy_path = artifacts / "evaluation/threshold.json"
    evaluation_path = artifacts / "evaluation/evaluation.json"
    split_path = artifacts / "splits/manifest.json"
    policy = json.loads(policy_path.read_text())
    evaluation = json.loads(evaluation_path.read_text())
    manifest = json.loads(split_path.read_text())
    model = policy["model_version"]
    cutoff = policy["threshold"]
    same_release_policy = (model == RELEASE_MODEL and cutoff == RELEASE_THRESHOLD
                           and policy["candidate_id"] == RELEASE_CANDIDATE)
    if not allow_reproduced_policy:
        _require(same_release_policy,
                 "These artifacts do not contain the released candidate/model/cutoff; "
                 "use --allow-reproduced-policy only for a separately trained run")
    _require(isinstance(model, str) and bool(model), "Expected a deployable model version")
    _require(isinstance(cutoff, (int, float)) and math.isfinite(cutoff) and 0 <= cutoff <= 1,
             "Expected a finite cutoff in [0, 1]")
    _require(policy["max_false_positive_rate"] == FPR_BUDGET and policy["comparison"] == ">=",
             "Unexpected release objective or comparison")
    _require(sha256_file(policy_path) == evaluation["threshold_policy_sha256"],
             "Evaluation policy file hash does not match the frozen record")
    labels = read_raw_labels(raw)
    memberships = verify_membership(
        read_local_parquet_rows(artifacts / "splits/assignments"), labels, policy, manifest,
    )
    candidate = policy["candidate_id"]
    paths = {
        "validation": artifacts / "validation" / run_id / "validation",
        "historical_holdout": artifacts / "evaluation/test_predictions",
    }
    scores, cohorts, summaries, score_digests = {}, {}, {}, {}
    for name, membership in (("validation", "validation"), ("historical_holdout", "test")):
        scores[name] = _candidate_scores(
            read_local_parquet_rows(paths[name]), candidate, memberships[membership], labels,
        )
        score_digests[name] = score_content_digest(scores[name], labels)
        if not allow_reproduced_policy:
            _require(score_digests[name] == RELEASE_SCORE_SHA256[name],
                     f"{name} score content differs from the audited original release; "
                     "use --allow-reproduced-policy only for a separately trained run")
        cohorts[name] = [(labels[event_id], score) for event_id, score in sorted(scores[name].items())]
        summaries[name] = summarize_scores(
            cohorts[name], policy["threshold"], bootstrap=bootstrap, seed=seed,
        )
        _compare_recorded_metrics(
            summaries[name], policy["validation"][candidate] if name == "validation" else evaluation["test"][candidate],
        )
    stream_parity = verify_sqlite(sqlite, model, cutoff, scores["historical_holdout"]) if sqlite else None
    result = {
        "experiment_id": output.name, "reference_release_commit": RELEASE_COMMIT,
        "working_repository_commit": _working_commit(),
        "model_version": model, "candidate_id": candidate,
        "scope": "reproduced run, not original release artifact audit" if allow_reproduced_policy else
                 "frozen release policy audit",
        "matches_reference_model_and_cutoff": same_release_policy,
        "matches_reference_score_content": score_digests == RELEASE_SCORE_SHA256,
        "score_content_sha256": score_digests,
        "score_digest_format": "UTF-8 compact JSON of [event_id, integer label, float.hex()] triples sorted by event_id",
        "dataset_sha256": sha256_file(raw), "raw_csv": str(raw),
        "split_manifest_sha256": sha256_file(split_path), "policy_sha256": sha256_file(policy_path),
        "evaluation_sha256": sha256_file(evaluation_path),
        "labeled_source_rows": len(labels), "split_ids_sha256": {
            name: _id_digest(ids) for name, ids in memberships.items()
        },
        "score_sources": {name: str(path) for name, path in paths.items()},
        "reader": "JDK 17 direct local Hadoop/Parquet files via bundled PySpark JARs (no Spark session)",
        "python": sys.version.split()[0], "platform": platform.platform(),
        "objective": {
            "rank": "mean out-of-fold AP (stepwise tie-grouped average precision)",
            "operating_point": "maximize recall within FPR budget; tie-break by higher precision then higher cutoff",
            "validation_fpr_budget": FPR_BUDGET,
            "test_policy": "historical holdout only; no selection, fitting, calibration or tuning",
            "new_model_claims": "development evidence only until a fresh labeled test cohort is available",
        },
        "uncertainty": {
            "level": 0.95, "binomial_method": "Wilson, conditional on frozen cutoff",
            "ap_method": "stratified percentile bootstrap with fixed observed prevalence",
            "bootstrap_repetitions": bootstrap, "bootstrap_seed": seed,
            "limitations": "Intervals condition on released scores, labels and model; they do not account for model "
                           "selection, repeated test examination, dependence between snapshots, or deployment drift.",
        },
        "cohorts": summaries, "stream_parity": stream_parity,
        "validation_budget_met": summaries["validation"]["false_positive_rate"] <= FPR_BUDGET,
        "historical_holdout_budget_met": summaries["historical_holdout"]["false_positive_rate"] <= FPR_BUDGET,
        "validation_and_holdout_membership_verified": True,
    }
    output.mkdir(parents=True)
    (output / "workload.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _table(output / "workload.csv", summaries)
    _plot_pr(output / "precision_recall.png", cohorts, summaries,
             "Reproduced frozen policy" if allow_reproduced_policy else "Frozen release")
    _plot_confusion(output / "confusion_matrix.png", summaries)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/machine failure.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--sqlite", type=Path, help="Optional frozen deployment database (read-only)")
    parser.add_argument("--output", type=Path, required=True, help="A fresh, local evidence directory")
    parser.add_argument("--bootstrap", type=int, default=1000, help="AP bootstrap replicates per cohort")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="assigned-v4", help="Validation subdirectory name")
    parser.add_argument("--allow-reproduced-policy", action="store_true",
                        help="Audit a newly trained run's independently frozen policy without claiming original release reproduction")
    args = parser.parse_args()
    result = audit_release(args.raw, args.artifacts, args.output, sqlite=args.sqlite,
                           bootstrap=args.bootstrap, seed=args.seed,
                           run_id=args.run_id, allow_reproduced_policy=args.allow_reproduced_policy)
    print(json.dumps({
        "cohorts": result["cohorts"], "stream_parity": result["stream_parity"],
        "evidence": str(args.output),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
