"""Freeze model and alert policy on development scores and evaluate untouched holdout scores."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
from typing import Iterable, Mapping

from deployment.platform_utils import spark_path
from deployment.threshold import BinaryScores, select_alert_threshold


DEFAULT_FPR_BUDGET = 0.05
EXPECTED_FOLDS = (0, 1, 2)
FAMILY_LABELS = {
    "majority": "Majority baseline",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosted_trees": "Gradient-boosted trees",
    "multilayer_perceptron": "Multilayer perceptron",
}


def score_groups(rows: Iterable[Mapping], *, out_of_fold: bool = False) -> dict:
    """Validate score coverage and group rows by candidate and stable event ID."""
    groups = defaultdict(dict)
    for row in rows:
        candidate_id = row["candidate_id"]
        event_id = row["event_id"]
        label = row["label"]
        probability = row["probability"]
        fold = row["fold"] if out_of_fold else None
        if not isinstance(candidate_id, str) or not candidate_id or not isinstance(event_id, str) or not event_id:
            raise ValueError("Score rows require candidate_id and event_id strings")
        if label not in (0, 1) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
            raise ValueError("Score rows require a binary label and a finite probability in [0, 1]")
        if out_of_fold and (not isinstance(fold, int) or isinstance(fold, bool) or fold not in EXPECTED_FOLDS):
            raise ValueError(f"Expected integer out-of-fold IDs {EXPECTED_FOLDS}")
        if event_id in groups[candidate_id]:
            raise ValueError(f"Duplicate score for {candidate_id} and {event_id}")
        groups[candidate_id][event_id] = (label, probability, fold)
    if not groups:
        raise ValueError("No score rows to evaluate")
    shared = {event_id: (label, fold) for event_id, (label, _, fold) in next(iter(groups.values())).items()}
    for candidate_id, events in groups.items():
        coverage = {event_id: (label, fold) for event_id, (label, _, fold) in events.items()}
        if coverage != shared:
            raise ValueError(f"Inconsistent event coverage, labels, or folds for {candidate_id}")
    return dict(groups)


def binary_scores(events: Mapping) -> BinaryScores:
    return BinaryScores((label, probability) for label, probability, _ in events.values())


def cross_validation_summary(groups: Mapping) -> dict:
    summaries = {}
    for candidate_id, events in groups.items():
        folds = defaultdict(dict)
        for event_id, row in events.items():
            folds[row[2]][event_id] = row
        if sorted(folds) != list(EXPECTED_FOLDS):
            raise ValueError(f"Missing evaluation folds for {candidate_id}")
        fold_results = []
        for fold, rows in sorted(folds.items()):
            metrics = binary_scores(rows)
            fold_results.append({"fold": fold, "pr_auc": metrics.pr_auc(), "rows": len(rows),
                                 "positive": metrics.positive, "negative": metrics.negative})
        values = [fold["pr_auc"] for fold in fold_results]
        summaries[candidate_id] = {
            "folds": fold_results,
            "mean_pr_auc": statistics.mean(values),
            "sd_pr_auc": statistics.stdev(values),
        }
    return summaries


def candidate_index(candidates: Iterable[Mapping]) -> dict:
    result = {}
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        family = candidate["family"]
        model_version = candidate.get("model_version")
        if any(not isinstance(value, str) or not value for value in (candidate_id, family)):
            raise ValueError("Candidate metadata requires candidate_id and family strings")
        if model_version is not None and (not isinstance(model_version, str) or not model_version):
            raise ValueError("A deployable candidate requires a nonempty model_version")
        if candidate_id in result:
            raise ValueError(f"Duplicate candidate metadata for {candidate_id}")
        result[candidate_id] = {"candidate_id": candidate_id, "family": family, "model_version": model_version}
    return result


def family_candidates(candidates: Mapping, summaries: Mapping) -> dict:
    families = defaultdict(list)
    for candidate_id, candidate in candidates.items():
        families[candidate["family"]].append(candidate_id)
    return {
        family: min(ids, key=lambda candidate: (-summaries[candidate]["mean_pr_auc"], candidate))
        for family, ids in sorted(families.items())
    }


def freeze_from_scores(
    oof_rows: Iterable[Mapping], validation_rows: Iterable[Mapping], candidates: Iterable[Mapping],
    output: Path, *, max_false_positive_rate: float = DEFAULT_FPR_BUDGET, registry_sha256: str | None = None,
) -> dict:
    """Persist a write-once set of thresholds before holdout scores can be opened."""
    oof = score_groups(oof_rows, out_of_fold=True)
    validation = score_groups(validation_rows)
    metadata = candidate_index(candidates)
    if set(oof) != set(metadata):
        raise ValueError("Out-of-fold scores must cover every registered candidate")
    cv = cross_validation_summary(oof)
    representatives = family_candidates(metadata, cv)
    required = set(representatives.values())
    if not required <= validation.keys() or not validation.keys() <= metadata.keys():
        raise ValueError("Validation scores must cover the CV-selected configuration of every model family")
    train_ids = set(next(iter(oof.values())))
    validation_ids = set(next(iter(validation.values())))
    if train_ids & validation_ids:
        raise ValueError("Training and validation event IDs overlap")

    validation_results = {}
    for candidate_id in sorted(required):
        scores = binary_scores(validation[candidate_id])
        point = select_alert_threshold(scores, max_false_positive_rate)
        validation_results[candidate_id] = {
            **metadata[candidate_id], **point.metrics(), "pr_auc": scores.pr_auc(), "roc_auc": scores.roc_auc(),
            "threshold_curve": [point.metrics() for point in scores.operational_points()],
        }
    deployable = [candidate_id for candidate_id in required if metadata[candidate_id]["model_version"] is not None]
    if not deployable:
        raise ValueError("No deployable fitted model in validation")
    winner = min(deployable, key=lambda candidate: (
        -validation_results[candidate]["pr_auc"], -cv[candidate]["mean_pr_auc"], candidate,
    ))
    frozen = {
        "source": "training folds and validation only",
        "registry_sha256": registry_sha256,
        "positive_class_index": 1,
        "comparison": ">=",
        "candidate_id": winner,
        "model_version": metadata[winner]["model_version"],
        "threshold": validation_results[winner]["threshold"],
        "max_false_positive_rate": max_false_positive_rate,
        "pr_auc_method": "stepwise area (average precision)",
        "family_candidates": representatives,
        "cross_validation": {candidate_id: {**metadata[candidate_id], **summary} for candidate_id, summary in cv.items()},
        "validation": validation_results,
        "development_event_ids": {"train": sorted(train_ids), "validation": sorted(validation_ids)},
    }
    write_json(output, frozen, overwrite=False)
    return frozen


def write_json(path: Path, data: Mapping, *, overwrite: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
            out.close()
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_frozen_policy(path: Path) -> tuple[dict, str]:
    content = Path(path).read_bytes()
    policy = json.loads(content)
    selected = policy["validation"][policy["candidate_id"]]
    if (policy["source"] != "training folds and validation only" or policy["comparison"] != ">="
            or policy["model_version"] != selected["model_version"] or policy["threshold"] != selected["threshold"]):
        raise ValueError("Invalid frozen evaluation policy")
    return policy, hashlib.sha256(content).hexdigest()


def evaluate_holdout(
    policy_path: Path, test_rows: Iterable[Mapping], output: Path, *, figures_dir: Path | None = None,
) -> dict:
    """Measure all frozen family representatives on the same independent held-out records."""
    policy, policy_hash = load_frozen_policy(policy_path)
    test = score_groups(test_rows)
    if set(test) != set(policy["family_candidates"].values()):
        raise ValueError("Test scores must match the frozen set of family representatives")
    test_ids = set(next(iter(test.values())))
    develop_ids = set(policy["development_event_ids"]["train"]) | set(policy["development_event_ids"]["validation"])
    if test_ids & develop_ids:
        raise ValueError("Held-out test overlaps development data")

    curves = {candidate_id: binary_scores(events) for candidate_id, events in test.items()}
    results = {}
    for candidate_id, scores in curves.items():
        representative = policy["validation"][candidate_id]
        point = scores.at_threshold(representative["threshold"])
        results[candidate_id] = {
            "family": representative["family"], "model_version": representative["model_version"],
            **point.metrics(), "pr_auc": scores.pr_auc(), "roc_auc": scores.roc_auc(),
        }
    report = {
        "selected_candidate": policy["candidate_id"],
        "model_version": policy["model_version"],
        "threshold": policy["threshold"],
        "threshold_comparison": policy["comparison"],
        "max_validation_false_positive_rate": policy["max_false_positive_rate"],
        "pr_auc_method": policy["pr_auc_method"],
        "threshold_policy_sha256": policy_hash,
        "family_candidates": policy["family_candidates"],
        "cross_validation": policy["cross_validation"],
        "validation": {candidate: {key: value for key, value in metrics.items() if key != "threshold_curve"}
                       for candidate, metrics in policy["validation"].items()},
        "test": results,
        "test_rows": len(test_ids),
    }
    if figures_dir is not None:
        plot_evaluation(policy, report, curves, figures_dir)
    write_json(output, report)
    return report


def plot_evaluation(policy: Mapping, report: Mapping, curves: Mapping, directory: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import numpy as np

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    figures = {}

    def chart(name, width=7, height=4.4):
        figure = Figure(figsize=(width, height), layout="constrained")
        FigureCanvasAgg(figure)
        figures[name] = figure
        return figure

    families = list(report["family_candidates"])
    ids = [report["family_candidates"][family] for family in families]
    labels = [FAMILY_LABELS.get(family, family) for family in families]
    winner = report["selected_candidate"]
    colors = ["#007f86" if candidate == winner else "#595f8e" for candidate in ids]
    cv = report["cross_validation"]
    measured = report["test"]
    comparison = chart("model_comparison", 10, 4.6)
    left, right = comparison.subplots(1, 2, sharey=True)
    left.barh(labels, [cv[c]["mean_pr_auc"] for c in ids],
              xerr=[cv[c]["sd_pr_auc"] for c in ids], color=colors, capsize=3)
    right.barh(labels, [measured[c]["pr_auc"] for c in ids], color=colors)
    left.set(xlim=(0, 1), xlabel="Mean PR area ± one fold SD", title="Training cross-validation")
    right.set(xlim=(0, 1), xlabel="PR area", title="Held-out test")
    comparison.suptitle("Failure ranking by model family · teal marks the frozen model")

    palette = ("#53458a", "#cf7b20", "#387156", "#905371", "#596371", "#396bb0")
    pr = chart("precision_recall", 8).subplots()
    roc = chart("roc_curve", 8).subplots()
    for index, (family, candidate_id) in enumerate(zip(labels, ids)):
        scores = curves[candidate_id]
        style = {"color": "#007f86" if candidate_id == winner else palette[index % len(palette)],
                 "linewidth": 2.5 if candidate_id == winner else 1.2}
        # The precision applicable to each interval is its right-endpoint precision.
        recall = [0.0, *(point.recall for point in scores.points)]
        precision = [scores.points[0].precision, *(point.precision for point in scores.points)]
        pr.step(recall, precision, where="pre", label=f"{family} · {scores.pr_auc():.3f}", **style)
        roc.plot([0.0, *(point.false_positive_rate for point in scores.points)], recall,
                 label=f"{family} · {scores.roc_auc():.3f}", **style)
    holdout = curves[winner]
    pr.axhline(holdout.positive / (holdout.positive + holdout.negative), color="#777777", linestyle=":",
               label="Test failure prevalence")
    roc.plot([0, 1], [0, 1], color="#777777", linestyle=":", label="Chance")
    pr.set(xlim=(0, 1), ylim=(0, 1.04), xlabel="Failure recall", ylabel="Failure precision",
           title="Held-out precision–recall curves")
    roc.set(xlim=(0, 1), ylim=(0, 1.04), xlabel="False-positive rate", ylabel="Failure recall",
            title="Held-out ROC curves")
    pr.legend(loc="upper right", frameon=False)
    roc.legend(loc="lower right", frameon=False)

    confusion = chart("confusion_matrix", 6, 5).subplots()
    counts = np.array(measured[winner]["confusion_matrix"])
    relative = counts / counts.sum(axis=1, keepdims=True)
    confusion.imshow(relative, cmap="GnBu", vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(counts):
        rate = relative[row, column]
        confusion.text(column, row, f"{count:,}\n{rate:.1%} of actual", ha="center", va="center",
                       color="white" if rate > 0.62 else "#092229", fontsize=12)
    confusion.set(xticks=(0, 1), yticks=(0, 1), xticklabels=("No alert", "Alert"),
                  yticklabels=("No failure", "Failure"), xlabel="Predicted", ylabel="Actual",
                  title=f"Held-out confusion matrix · {labels[ids.index(winner)]}")

    threshold_axis = chart("threshold_analysis", 8).subplots()
    validation = policy["validation"][winner]
    values = sorted(validation["threshold_curve"], key=lambda point: point["threshold"])
    for metric, label, color in (("recall", "Failure recall", "#007f86"), ("precision", "Failure precision", "#53458a"),
                                 ("false_positive_rate", "False-positive rate", "#cf7b20")):
        threshold_axis.step([v["threshold"] for v in values], [v[metric] for v in values], where="pre",
                            label=label, color=color)
    threshold_axis.axvline(policy["threshold"], color="#222222", linestyle="--",
                          label=f"Frozen threshold {policy['threshold']:.4g}")
    threshold_axis.axhline(policy["max_false_positive_rate"], color="#cf7b20", linestyle=":",
                          label="Validation false-positive budget")
    threshold_axis.set(xlim=(0, 1), ylim=(0, 1.04), xlabel="Threshold (alert when probability ≥ threshold)",
                       ylabel="Rate", title="Validation threshold trade-offs")
    threshold_axis.legend(loc="best", frameon=False)
    for name, figure in figures.items():
        figure.savefig(directory / f"{name}.png", dpi=170, facecolor="white")



def read_registry(directory: Path) -> tuple[list[dict], str]:
    content = (Path(directory) / "registry.json").read_bytes()
    return json.loads(content)["candidates"], hashlib.sha256(content).hexdigest()


def freeze_spark_run(
    spark, development_directory: Path, policy_path: Path, *,
    max_false_positive_rate: float = DEFAULT_FPR_BUDGET,
) -> dict:
    """Read only saved training OOF and validation predictions for freezing."""
    development_directory = Path(development_directory).resolve()
    candidates, registry_hash = read_registry(development_directory)
    scores = [spark.read.parquet(spark_path(development_directory / split)) for split in ("oof", "validation")]
    return freeze_from_scores(
        scores[0].toLocalIterator(), scores[1].toLocalIterator(), candidates, policy_path,
        max_false_positive_rate=max_false_positive_rate, registry_sha256=registry_hash,
    )


def evaluate_registered_holdout(
    spark, development_directory: Path, split_root: Path, model_root: Path, policy_path: Path,
    report_path: Path, figures_dir: Path, *, predictions_path: Path,
) -> dict:
    """Load a frozen policy before opening test and score the five representatives."""
    from functools import reduce

    from deployment.model_registry import load_registered_model
    from deployment.models import score_candidate
    from deployment.splitting import load_split

    policy, _ = load_frozen_policy(policy_path)
    candidates, registry_hash = read_registry(development_directory)
    if policy["registry_sha256"] != registry_hash:
        raise ValueError("The registry differs from the registry used to freeze the policy")
    registry = {entry["candidate_id"]: entry for entry in candidates}
    holdout = load_split(spark, Path(split_root).resolve(), "test").drop("fold")
    scored = []
    for candidate_id in policy["family_candidates"].values():
        entry = registry[candidate_id]
        if entry["model_version"] is None:
            outcomes = score_candidate(
                holdout, candidate_id, constant_probability=entry["parameters"]["constant_probability"],
            )
        else:
            model = load_registered_model(model_root, entry["model_version"])
            outcomes = score_candidate(holdout, candidate_id, model=model)
        scored.append(outcomes)
    predictions_path = Path(predictions_path).resolve()
    reduce(lambda left, right: left.unionByName(right), scored).write.mode("errorifexists").parquet(spark_path(predictions_path))
    rows = spark.read.parquet(spark_path(predictions_path)).toLocalIterator()
    return evaluate_holdout(policy_path, rows, report_path, figures_dir=figures_dir)

def jsonl_rows(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    freeze = commands.add_parser("freeze", help="Choose thresholds from development predictions")
    freeze.add_argument("--oof", type=Path, required=True, help="Training OOF scores in JSON Lines format")
    freeze.add_argument("--validation", type=Path, required=True, help="Validation scores in JSON Lines format")
    freeze.add_argument("--candidates", type=Path, required=True, help="JSON array of candidate metadata")
    freeze.add_argument("--policy", type=Path, default=Path("artifacts/evaluation/threshold.json"))
    freeze.add_argument("--max-fpr", type=float, default=DEFAULT_FPR_BUDGET)
    report = commands.add_parser("test", help="Evaluate frozen choices on held-out test predictions")
    report.add_argument("--test", type=Path, required=True, help="Held-out scores in JSON Lines format")
    report.add_argument("--policy", type=Path, default=Path("artifacts/evaluation/threshold.json"))
    report.add_argument("--output", type=Path, default=Path("artifacts/evaluation/evaluation.json"))
    report.add_argument("--figures", type=Path, default=Path("visualizations"))
    freeze_spark = commands.add_parser("freeze-spark", help="Freeze from the trained Spark run's development scores")
    freeze_spark.add_argument("--max-fpr", type=float, default=DEFAULT_FPR_BUDGET)
    report_spark = commands.add_parser("test-spark", help="Score the untouched test split with the frozen Spark models")
    report_spark.add_argument("--split-root", type=Path, default=Path("artifacts/splits"))
    report_spark.add_argument("--model-root", type=Path, default=Path("artifacts/models"))
    report_spark.add_argument("--output", type=Path, default=Path("artifacts/evaluation/evaluation.json"))
    report_spark.add_argument("--predictions", type=Path, default=Path("artifacts/evaluation/test_predictions"))
    report_spark.add_argument("--figures", type=Path, default=Path("visualizations"))
    for command in (freeze_spark, report_spark):
        command.add_argument("--development", type=Path, default=Path("artifacts/validation/assigned-v4"))
        command.add_argument("--policy", type=Path, default=Path("artifacts/evaluation/threshold.json"))
        command.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    if args.action == "freeze":
        candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
        output = freeze_from_scores(jsonl_rows(args.oof), jsonl_rows(args.validation), candidates,
                                    args.policy, max_false_positive_rate=args.max_fpr)
    elif args.action == "test":
        output = evaluate_holdout(args.policy, jsonl_rows(args.test), args.output, figures_dir=args.figures)
    else:
        from deployment.stream import spark_session

        spark = spark_session("Predictive Maintenance model evaluation", args.master, shuffle_partitions=4)
        spark.sparkContext.setLogLevel("WARN")
        try:
            if args.action == "freeze-spark":
                output = freeze_spark_run(spark, args.development, args.policy, max_false_positive_rate=args.max_fpr)
            else:
                output = evaluate_registered_holdout(
                    spark, args.development, args.split_root, args.model_root, args.policy, args.output, args.figures,
                    predictions_path=args.predictions,
                )
        finally:
            spark.stop()
    print(json.dumps({key: output[key] for key in ("model_version", "threshold")}))


if __name__ == "__main__":
    main()
