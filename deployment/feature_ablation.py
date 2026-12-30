"""Compare engineered feature subsets on the fixed development folds and validation cohort.

The original test set is never opened. This experiment does not select a new
released model; the validation results are exploratory because the cohort was
used during the original release. Each policy is chosen from pooled training
out-of-fold scores and is applied without retuning to validation.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

from pyspark.ml import Pipeline, PipelineModel
from pyspark.sql import DataFrame, SparkSession, functions as F

from deployment.dataset_provenance import verify_snapshot_provenance
from deployment.features import (
    FEATURE_INPUTS, FEATURE_SETS, FEATURE_VECTOR_COL, feature_stages, selected_numeric_inputs,
)
from deployment.model_registry import safe_token, save_model, write_json
from deployment.models import Candidate, build_classifier, score_candidate, with_balanced_weights
from deployment.platform_utils import spark_path
from deployment.splitting import ASSIGNMENT_FIELDS, load_split
from deployment.stream import ScoringBundle, score_records, spark_session
from deployment.threshold import BinaryScores, OperatingPoint, select_alert_threshold
from deployment.train import train_fold_counts

DEFAULT_RAW_PATH = Path("data/raw/machine failure.csv")

ABLATION_CANDIDATES = tuple(
    Candidate(name, "gradient_boosted_trees", name, weighted=True)
    for name in FEATURE_SETS
)

DERIVED_DEFINITIONS = {
    "temperature_difference_k": {"formula": "process_temperature_k - air_temperature_k", "unit": "K"},
    "mechanical_power_w": {"formula": "torque_nm * rotational_speed_rpm * 2 * pi / 60", "unit": "W"},
    "torque_wear_nm_min": {"formula": "torque_nm * tool_wear_min", "unit": "N·m·min"},
}

# A fitting transformation may draw or repeat fitting rows only; every scored
# fold and validation cohort keeps its original event IDs and prevalence.
FittingPreparation = Callable[[DataFrame, Candidate, int, int | None], tuple[DataFrame, dict]]


def _binary_class_counts(records: DataFrame) -> tuple[int, int]:
    counts = {row.label: row["count"] for row in records.groupBy("label").count().collect()}
    if set(counts) != {0, 1} or min(counts.values()) < 1:
        raise ValueError("Every fitting and evaluation subset requires both binary labels")
    return counts[0], counts[1]


def _cohort_index(records: DataFrame, *, folds: bool) -> dict[str, tuple[int, int | None]]:
    rows = records.select("event_id", "label", *(["fold"] if folds else [])).collect()
    result = {}
    for row in rows:
        event = row.event_id
        if not isinstance(event, str) or not event.strip() or event in result or row.label not in (0, 1):
            raise ValueError("Cohorts require distinct, nonempty event IDs and binary labels")
        fold = row.fold if folds else None
        if folds and (not isinstance(fold, int) or fold < 0):
            raise ValueError("Training rows require a valid fold number")
        result[event] = (int(row.label), fold)
    if not result:
        raise ValueError("Cannot score an empty cohort")
    return result


def cohort_hash(index: dict[str, tuple[int, int | None]]) -> str:
    """Stable membership, label, and fold fingerprint independent of partition order."""
    rows = [[event, label, fold] for event, (label, fold) in sorted(index.items())]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def validate_scored_rows(rows, expected, *, with_folds):
    """Fail closed on missed, duplicate, relabeled, or out-of-fold events."""
    observed = {}
    for row in rows:
        event = row["event_id"]
        if event in observed:
            raise ValueError("Repeated event ID in scored cohort")
        if row["label"] not in (0, 1):
            raise ValueError("Scored row has a non-binary label")
        label = int(row["label"])
        fold = row["fold"] if with_folds else None
        if expected.get(event) != (label, fold):
            raise ValueError("Score event, label, or fold does not match fixed cohort")
        probability = float(row["probability"])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Score must be finite and in [0, 1]")
        observed[event] = (label, probability)
    if set(observed) != set(expected):
        raise ValueError("Score coverage differs from the fixed cohort")
    return observed


def metric_summary(scores: BinaryScores, point: OperatingPoint) -> dict:
    metrics = point.metrics()
    tn, fp = metrics["confusion_matrix"][0]
    fn, tp = metrics["confusion_matrix"][1]
    return {
        **metrics,
        "average_precision": scores.pr_auc(),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "false_alerts_per_1000": 1000 * fp / metrics["rows"],
    }


def evaluate_development_scores(oof_rows, validation_rows, train_index, validation_index, *, max_false_positive_rate=0.05):
    """Freeze policy on OOF training predictions, then score original validation IDs."""
    if set(train_index) & set(validation_index):
        raise ValueError("Training and validation cohorts overlap")
    oof = validate_scored_rows(oof_rows, train_index, with_folds=True)
    validation = validate_scored_rows(validation_rows, validation_index, with_folds=False)
    oof_scores = BinaryScores(oof.values())
    policy = select_alert_threshold(oof_scores, max_false_positive_rate)
    validation_scores = BinaryScores(validation.values())
    folds = []
    for fold in sorted({entry[1] for entry in train_index.values()}):
        fold_scores = BinaryScores(oof[event] for event, entry in train_index.items() if entry[1] == fold)
        folds.append({
            "fold": fold,
            **metric_summary(fold_scores, fold_scores.at_threshold(policy.threshold)),
        })
    aps = [fold["average_precision"] for fold in folds]
    return {
        "threshold_source": "pooled_train_out_of_fold",
        "threshold": policy.threshold,
        "target_non_failure_fpr": max_false_positive_rate,
        "mean_fold_average_precision": statistics.mean(aps),
        "sd_fold_average_precision": statistics.stdev(aps) if len(aps) > 1 else 0.0,
        "folds": folds,
        "pooled_oof": metric_summary(oof_scores, policy),
        "validation": metric_summary(validation_scores, validation_scores.at_threshold(policy.threshold)),
    }


def _default_preparation(records, candidate, seed, fold):
    return records, {"method": "none"}


def _fit_one(records, candidate, counts_before, seed, fold, prepare_fitting):
    # Fit preprocessing on the original fitting fold, not on resampled rows:
    # the imbalance comparison must hold the preprocessing procedure and its
    # learned statistics constant while changing only classifier fitting.
    started = perf_counter()
    preprocessor = Pipeline(
        stages=feature_stages(candidate.feature_set, scale=candidate.scale),
    ).fit(records)
    preprocessor_seconds = perf_counter() - started

    preparation_started = perf_counter()
    sampled, preparation = prepare_fitting(records, candidate, seed, fold)
    if not isinstance(preparation, dict):
        raise TypeError("Fitting preparation metadata must be a dictionary")
    sampled = sampled.select("event_id", "label", "fold", *FEATURE_INPUTS).persist()
    try:
        # A resampling transformation may only retain or repeat unchanged
        # original rows. Null-safe matching preserves nullable sensor fields.
        membership_fields = ("event_id", "label", "fold", *FEATURE_INPUTS)
        condition = F.lit(True)
        for name in membership_fields:
            condition = condition & F.col(f"sample.{name}").eqNullSafe(F.col(f"original.{name}"))
        if sampled.alias("sample").join(records.alias("original"), condition, "left_anti").limit(1).count():
            raise ValueError("Fitting preparation introduced an event or changed any original fitting row")
        counts_after = _binary_class_counts(sampled)
        if sampled.count() != sum(counts_after):
            raise ValueError("Fitting preparation returned inconsistent class counts")
        preparation_seconds = perf_counter() - preparation_started
        classifier_started = perf_counter()
        transformed = preprocessor.transform(sampled).select(FEATURE_VECTOR_COL, "label").persist()
        try:
            width = transformed.select(FEATURE_VECTOR_COL).first()[0].size if candidate.scale else None
            estimator, parameters = build_classifier(candidate, seed, input_size=width)
            classifier_rows = with_balanced_weights(transformed, counts_after) if candidate.weighted else transformed
            classifier = estimator.fit(classifier_rows)
        finally:
            transformed.unpersist()
        model = PipelineModel(stages=[*preprocessor.stages, classifier])
        return model, parameters, {
            **preparation,
            "fold": fold,
            "before": {"non_failure": counts_before[0], "failure": counts_before[1]},
            "after": {"non_failure": counts_after[0], "failure": counts_after[1]},
            "preprocessing_fit_on": "original_unsampled_fitting_subset",
            "preprocessing_fit_seconds": preprocessor_seconds,
            "resampling_and_verification_seconds": preparation_seconds,
            "classifier_fit_seconds": perf_counter() - classifier_started,
            "total_fit_seconds": perf_counter() - started,
        }
    finally:
        sampled.unpersist()


def _write_table(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("Cannot write an empty experiment table")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _revision():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            check=True, capture_output=True, text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _check_manifest(path, train, validation, sizes):
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    for name, index in (("train", train), ("validation", validation)):
        expected = manifest["splits"][name]
        positives = sum(value[0] for value in index.values())
        if (len(index), positives) != (expected["rows"], expected["failure"]):
            raise ValueError(f"The {name} split disagrees with its manifest")
    for fold, (negative, positive) in sizes.items():
        expected = manifest["train_folds"][str(fold)]
        if (negative, positive) != (expected["non_failure"], expected["failure"]):
            raise ValueError(f"The training fold {fold} disagrees with its manifest")
    return {"path": str(path / "manifest.json"), "sha256": hashlib.sha256(raw).hexdigest(), "seed": manifest["seed"]}


def _check_serving_parity(spark, model, path, version, candidate, validation, score_lookup, threshold):
    """Use the production scoring path with persisted model and label-free input."""
    import pyspark
    from deployment.features import FEATURE_INPUT_SCHEMA

    rows = validation.select("event_id", *FEATURE_INPUTS).orderBy("event_id").limit(32)
    bundle = ScoringBundle(
        model=model, model_uri=str(path), model_version=version, input_schema=FEATURE_INPUT_SCHEMA,
        threshold=threshold, positive_class_index=1,
    )
    served = {
        row.event_id: float(row.probability)
        for row in score_records(rows, bundle).collect()
    }
    expected_ids = {row.event_id for row in rows.select("event_id").collect()}
    if not served or set(served) != expected_ids:
        raise RuntimeError("Serving path failed to reproduce the parity probe IDs")
    maximum_delta = max(abs(score - score_lookup[event][1]) for event, score in served.items())
    if maximum_delta > 1e-10 or any(
        (score >= threshold) != (score_lookup[event][1] >= threshold) for event, score in served.items()
    ):
        raise RuntimeError(f"Serving scores differ from offline validation scores for {candidate.candidate_id}")
    return {"label_free_rows": len(served), "max_absolute_score_delta": maximum_delta, "spark_version": pyspark.__version__}


def _plot(results, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    names = [item["candidate"]["candidate_id"] for item in results]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, len(names) * 0.55)))
    y = range(len(names))
    axes[0].barh(y, [item["mean_fold_average_precision"] for item in results], color="#2563eb")
    for index, item in enumerate(results):
        axes[0].scatter([fold["average_precision"] for fold in item["folds"]], [index] * len(item["folds"]),
                        color="#f59e0b", edgecolor="#78350f", zorder=3, s=25)
    axes[0].set(yticks=list(y), yticklabels=names, xlim=(0, 1), xlabel="Average precision", title="Train-fold AP (points: folds)")
    axes[1].barh(y, [item["validation"]["recall"] for item in results], color="#0f766e")
    axes[1].set(yticks=list(y), yticklabels=names, xlim=(0, 1), xlabel="Recall", title="Validation at frozen train-OOF cutoff")
    for index, item in enumerate(results):
        metric = item["validation"]
        axes[1].text(0.02, index, f"FPR={metric['false_positive_rate']:.1%}, false alerts={metric['false_positive']}",
                     va="center", color="#111827", bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def _plot_validation_pr(results, stage):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    for entry in results:
        name = entry["candidate"]["candidate_id"]
        rows = json.loads((stage / name / "validation_scores.json").read_text())
        scores = BinaryScores((row["label"], row["probability"]) for row in rows)
        recalls = [0.0, *(point.recall for point in scores.points)]
        precisions = [1.0, *(point.precision for point in scores.points)]
        ax.step(recalls, precisions, where="pre", label=f"{name} (AP {scores.pr_auc():.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision",
           title="Exploratory validation precision–recall curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(stage / "validation_precision_recall.png", dpi=180)
    plt.close(fig)


def run_development_experiment(
    spark: SparkSession,
    split_root: str | Path,
    output: str | Path,
    *,
    candidates: tuple[Candidate, ...],
    experiment_id: str,
    seed: int = 42,
    max_false_positive_rate: float = 0.05,
    prepare_fitting: FittingPreparation | None = None,
    raw_path: str | Path = DEFAULT_RAW_PATH,
) -> dict:
    """Run fixed train-fold/validation comparisons and publish one immutable local run."""
    safe_token(experiment_id)
    if not candidates or len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("Supply nonempty, uniquely named experiment candidates")
    if len({(item.family, item.scale) for item in candidates}) != 1:
        raise ValueError("Hold estimator family and scaling configuration constant")
    if not 0 <= max_false_positive_rate <= 1:
        raise ValueError("The FPR operating budget must be between zero and one")
    for candidate in candidates:
        safe_token(candidate.candidate_id)
        selected_numeric_inputs(candidate.feature_set)
    destination = Path(output).resolve()
    if destination.exists():
        raise FileExistsError(f"Choose an unused output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    prepare_fitting = prepare_fitting or _default_preparation
    split_root = Path(split_root).resolve()
    # Read only the development snapshot partitions and the frozen assignment
    # metadata. Reuse precisely the audited rows, not a later Parquet reread.
    training_raw = load_split(spark, split_root, "train")
    validation_raw = load_split(spark, split_root, "validation")
    train_rows = [row.asDict() for row in training_raw.collect()]
    validation_rows = [row.asDict() for row in validation_raw.collect()]
    assignment_rows = [
        row.asDict() for row in spark.read.parquet(spark_path(split_root / "assignments"))
        .select(*ASSIGNMENT_FIELDS).collect()
    ]
    provenance = verify_snapshot_provenance(
        {"train": train_rows, "validation": validation_rows}, assignment_rows, raw_path,
    )
    training = (
        spark.createDataFrame(train_rows, schema=training_raw.schema)
        .select("event_id", "label", "fold", *FEATURE_INPUTS)
        .repartition(2, "event_id").sortWithinPartitions("event_id").persist()
    )
    validation = (
        spark.createDataFrame(validation_rows, schema=validation_raw.schema)
        .select("event_id", "label", *FEATURE_INPUTS).persist()
    )
    try:
        train_index = _cohort_index(training, folds=True)
        validation_index = _cohort_index(validation, folds=False)
        if set(train_index) & set(validation_index):
            raise ValueError("Train and validation event IDs overlap")
        sizes = train_fold_counts(training)
        total_counts = tuple(sum(counts[i] for counts in sizes.values()) for i in (0, 1))
        _binary_class_counts(validation)
        manifest = _check_manifest(split_root, train_index, validation_index, sizes)

        with TemporaryDirectory(prefix=f".{experiment_id}-", dir=destination.parent) as temporary:
            stage = Path(temporary) / destination.name
            stage.mkdir()
            results = []
            fold_table = []
            for candidate in candidates:
                candidate_path = stage / candidate.candidate_id
                candidate_path.mkdir()
                fits, predictions = [], []
                for fold, fold_counts in sizes.items():
                    fitting = training.where(F.col("fold") != fold)
                    held = training.where(F.col("fold") == fold)
                    allowed = tuple(total_counts[i] - fold_counts[i] for i in (0, 1))
                    model, parameters, fit = _fit_one(fitting, candidate, allowed, seed, fold, prepare_fitting)
                    fits.append(fit)
                    predictions.extend(row.asDict() for row in score_candidate(held, candidate.candidate_id, model=model).collect())
                    print(f"{experiment_id}: {candidate.candidate_id} fold {fold} complete", flush=True)

                model, parameters, fit = _fit_one(training, candidate, total_counts, seed, None, prepare_fitting)
                fits.append(fit)
                version = safe_token(f"{experiment_id}-{candidate.candidate_id}")
                model_path = candidate_path / version
                restored = save_model(model, model_path, version, {
                    **asdict(candidate), "parameters": parameters, "seed": seed,
                    "spark_version": spark.version, "train_rows": sum(fit["after"].values()),
                    "original_train_rows": sum(total_counts), "development_only": True,
                })
                validation_rows = [row.asDict() for row in score_candidate(validation, candidate.candidate_id, model=model).collect()]
                metrics = evaluate_development_scores(
                    predictions, validation_rows, train_index, validation_index,
                    max_false_positive_rate=max_false_positive_rate,
                )
                lookup = validate_scored_rows(validation_rows, validation_index, with_folds=False)
                parity = _check_serving_parity(
                    spark, restored, model_path / "pipeline", version, candidate, validation, lookup, metrics["threshold"],
                )
                entry = {
                    "candidate": asdict(candidate), "numeric_features_in_vector_order": selected_numeric_inputs(candidate.feature_set),
                    "parameters": parameters, "model_version": version, "fitting": fits,
                    "serving_parity": parity, **metrics,
                }
                write_json(candidate_path / "metrics.json", entry)
                write_json(candidate_path / "oof_scores.json", predictions)
                write_json(candidate_path / "validation_scores.json", validation_rows)
                write_json(candidate_path / "threshold.json", {
                    "model_version": version, "threshold": metrics["threshold"], "threshold_source": metrics["threshold_source"],
                    "development_only": True,
                })
                results.append(entry)
                for fold in metrics["folds"]:
                    fold_table.append({
                        "candidate": candidate.candidate_id, "fold": fold["fold"],
                        "average_precision": fold["average_precision"], "recall": fold["recall"], "precision": fold["precision"],
                        "false_positive_rate": fold["false_positive_rate"], "false_alerts": fold["false_positive"],
                        "missed_failures": fold["false_negative"], "threshold": fold["threshold"],
                    })
                print(f"{experiment_id}: {candidate.candidate_id} validation complete", flush=True)
            reference = results[0]
            reference_fold_ap = {fold["fold"]: fold["average_precision"] for fold in reference["folds"]}
            for entry in results:
                entry["mean_paired_fold_ap_delta_vs_reference"] = statistics.mean(
                    fold["average_precision"] - reference_fold_ap[fold["fold"]] for fold in entry["folds"]
                )
            for fold in fold_table:
                fold["ap_delta_vs_reference"] = fold["average_precision"] - reference_fold_ap[fold["fold"]]
            ranked = sorted(results, key=lambda row: (-row["mean_fold_average_precision"], row["candidate"]["candidate_id"]))
            report = {
                "experiment_id": experiment_id,
                "scope": "Development-only snapshot classification; historical validation exploratory, no fresh test claims",
                "status": "complete",
                "selection_rule": "Maximum unweighted mean fold AP; lexical candidate ID resolves exact ties",
                "fold_operating_metrics": "Descriptive at cutoff selected from pooled training OOF scores",
                "paired_ap_reference": reference["candidate"]["candidate_id"],
                "preprocessing_fit": "Original unsampled fitting fold, then apply to fitting rows after any resampling",
                "max_non_failure_fpr": max_false_positive_rate,
                "recommended_development_candidate": ranked[0]["candidate"]["candidate_id"],
                "seed": seed,
                "environment": {
                    "git_revision": _revision(), "python": sys.version, "host": platform.platform(),
                    "spark": spark.version, "spark_master": spark.sparkContext.master,
                    "spark_application_id": spark.sparkContext.applicationId,
                },
                "split_manifest": manifest,
                "snapshot_provenance": provenance,
                "train_cohort_sha256": cohort_hash(train_index),
                "validation_cohort_sha256": cohort_hash(validation_index),
                "train_rows": len(train_index), "validation_rows": len(validation_index),
                "derived_definitions": DERIVED_DEFINITIONS,
                "ranking": [item["candidate"]["candidate_id"] for item in ranked],
                "candidates": results,
            }
            write_json(stage / "summary.json", report)
            _write_table(stage / "paired_folds.csv", fold_table)
            _write_table(stage / "validation_summary.csv", [{
                "candidate": entry["candidate"]["candidate_id"],
                "mean_fold_average_precision": entry["mean_fold_average_precision"],
                "sd_fold_average_precision": entry["sd_fold_average_precision"],
                "mean_paired_fold_ap_delta_vs_reference": entry["mean_paired_fold_ap_delta_vs_reference"],
                "validation_average_precision": entry["validation"]["average_precision"],
                "validation_recall": entry["validation"]["recall"],
                "validation_precision": entry["validation"]["precision"],
                "validation_fpr": entry["validation"]["false_positive_rate"],
                "false_alerts": entry["validation"]["false_positive"],
                "missed_failures": entry["validation"]["false_negative"],
                "threshold": entry["threshold"],
            } for entry in ranked])
            _plot(results, stage / "development_comparison.png")
            _plot_validation_pr(results, stage)
            stage.rename(destination)
        return report
    finally:
        training.unpersist()
        validation.unpersist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH, help="Pinned Kaggle v4 source CSV used to verify cohort provenance")
    parser.add_argument("--output", type=Path, required=True, help="Unused local output directory")
    parser.add_argument("--experiment-id", default="feature-ablation-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    spark = spark_session("Predictive Maintenance feature ablation", args.master, shuffle_partitions=4)
    spark.sparkContext.setLogLevel("WARN")
    try:
        report = run_development_experiment(
            spark, args.split_root, args.output, candidates=ABLATION_CANDIDATES,
            experiment_id=args.experiment_id, seed=args.seed, max_false_positive_rate=args.max_fpr,
            raw_path=args.raw,
        )
        print(f"Completed {len(report['candidates'])} variants: {report['recommended_development_candidate']}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
