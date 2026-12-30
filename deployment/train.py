"""Fit Spark snapshot candidates with train-only folds and untouched validation prevalence."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from pyspark.ml import Pipeline, PipelineModel
from pyspark.sql import DataFrame, SparkSession, functions as F

from deployment.features import FEATURE_INPUTS, FEATURE_VECTOR_COL, feature_stages
from deployment.model_registry import safe_token, save_model, write_json
from deployment.models import (
    CANDIDATES,
    CLASS_WEIGHT,
    Candidate,
    build_classifier,
    score_candidate,
    with_balanced_weights,
)
from deployment.platform_utils import spark_path
from deployment.splitting import load_split
from deployment.stream import spark_session


def train_fold_counts(training: DataFrame) -> dict[int, tuple[int, int]]:
    """Read counts once so each fitting subset can get its own class weights."""
    counts: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for row in training.groupBy("fold", "label").count().collect():
        if row.fold is None or row.label not in (0, 1):
            raise ValueError("Train-only CV requires valid folds and binary labels")
        counts[row.fold][int(row.label)] = row["count"]
    if set(counts) != set(range(len(counts))) or len(counts) < 2:
        raise ValueError("The training fold IDs must be contiguous from 0")
    if any(min(row) < 1 for row in counts.values()):
        raise ValueError("Every training fold must contain both labels")
    return {fold: (row[0], row[1]) for fold, row in sorted(counts.items())}


def fit_candidates(
    records: DataFrame, candidates: Sequence[Candidate], counts: tuple[int, int], seed: int,
) -> Iterator[tuple[Candidate, PipelineModel | None, dict]]:
    """Fit fresh fold preprocessing and reuse it among candidates with identical features."""
    by_preprocessing: dict[tuple[str, bool], list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        if candidate.family == "majority":
            yield candidate, None, {"constant_probability": float(counts[1] > counts[0])}
        else:
            by_preprocessing[candidate.feature_set, candidate.scale].append(candidate)

    for (feature_set, scale), group in by_preprocessing.items():
        preprocessor = Pipeline(stages=feature_stages(feature_set, scale=scale)).fit(records)
        fitted_rows = preprocessor.transform(records).select(FEATURE_VECTOR_COL, "label").persist()
        try:
            size = fitted_rows.select(FEATURE_VECTOR_COL).first()[0].size if scale else None
            for candidate in group:
                estimator, parameters = build_classifier(candidate, seed, input_size=size)
                fitting = with_balanced_weights(fitted_rows, counts) if candidate.weighted else fitted_rows
                classifier = estimator.fit(fitting)
                yield candidate, PipelineModel(stages=[*preprocessor.stages, classifier]), parameters
        finally:
            fitted_rows.unpersist()


def verify_model_reload(
    before: PipelineModel, after: PipelineModel, validation: DataFrame, candidate: Candidate,
) -> dict:
    """Check that saved stages score label-free sensor rows identically."""
    probe = validation.select("event_id", *FEATURE_INPUTS).orderBy("event_id").limit(32)
    original = score_candidate(probe, candidate.candidate_id, model=before).orderBy("event_id").collect()
    restored = score_candidate(probe, candidate.candidate_id, model=after).orderBy("event_id").collect()
    if not original or original != restored:
        raise RuntimeError(f"The saved pipeline changed label-free scores for {candidate.candidate_id}")
    return {"label_free_rows": len(original), "exact_probability_match": True}


def validate_score_coverage(
    oof: DataFrame,
    validation: DataFrame,
    sizes: dict[int, tuple[int, int]],
    validation_rows: int,
    candidate_ids: set[str],
) -> list[dict]:
    invalid = (
        F.col("probability").isNull()
        | F.isnan("probability")
        | ~F.col("probability").between(0.0, 1.0)
    )
    count_fields = (
        F.count("*").alias("rows"),
        F.countDistinct("event_id").alias("events"),
        F.count(F.when(invalid, 1)).alias("invalid"),
    )
    seen = set()
    for row in oof.groupBy("candidate_id", "fold").agg(*count_fields).collect():
        if row.rows != sum(sizes[row.fold]) or row.events != row.rows or row.invalid:
            raise RuntimeError(f"Unexpected out-of-fold scores for {row.candidate_id}, fold {row.fold}")
        seen.add((row.candidate_id, row.fold))
    if seen != {(candidate_id, fold) for candidate_id in candidate_ids for fold in sizes}:
        raise RuntimeError("Some candidates or out-of-fold partitions were not scored")

    summary = validation.groupBy("candidate_id").agg(
        *count_fields,
        F.sum("label").cast("long").alias("failures"),
        F.avg(F.pow(F.col("probability") - F.col("label"), 2)).alias("brier_score"),
        F.avg(((F.col("probability") >= 0.5).cast("double") == F.col("label")).cast("double"))
        .alias("accuracy_at_0_5"),
    ).orderBy("candidate_id").collect()
    if {row.candidate_id for row in summary} != candidate_ids or any(
        row.rows != validation_rows or row.events != row.rows or row.invalid for row in summary
    ):
        raise RuntimeError("Some validation predictions were missing, repeated, or invalid")
    return [
        {key: value for key, value in row.asDict().items() if key not in {"events", "invalid"}}
        for row in summary
    ]


def train_models(
    spark: SparkSession,
    split_root: str | Path,
    artifacts: str | Path,
    *,
    run_id: str = "assigned-v4",
    seed: int = 42,
    candidate_ids: Sequence[str] | None = None,
) -> dict:
    """Write fitted models and reproducible scores without opening the test partition."""
    safe_token(run_id)
    wanted = set(candidate_ids) if candidate_ids is not None else {item.candidate_id for item in CANDIDATES}
    candidates = [item for item in CANDIDATES if item.candidate_id in wanted]
    if not wanted or len(candidates) != len(wanted):
        raise ValueError("Select one or more known model candidate IDs")

    artifacts = Path(artifacts).resolve()
    validation_root = artifacts / "validation" / run_id
    versions = {
        item.candidate_id: safe_token(f"{run_id}-{item.candidate_id}")
        for item in candidates if item.family != "majority"
    }
    model_root = artifacts / "models"
    if validation_root.exists() or any((model_root / version).exists() for version in versions.values()):
        raise FileExistsError(f"Artifacts for {run_id!r} already exist. Choose a new run ID.")
    validation_root.parent.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    training = load_split(spark, split_root, "train").repartition(2, "event_id")
    training = training.sortWithinPartitions("event_id").persist()
    validation = load_split(spark, split_root, "validation").drop("fold", "split").persist()
    try:
        sizes = train_fold_counts(training)
        counts = tuple(sum(row[i] for row in sizes.values()) for i in (0, 1))
        validation_rows = validation.count()
        if not validation_rows:
            raise ValueError("Validation requires records")
        if training.join(validation, "event_id", "left_semi").limit(1).count():
            raise ValueError("Train and validation event IDs overlap")

        with TemporaryDirectory(prefix=f".{run_id}-", dir=artifacts) as temporary:
            staging = Path(temporary)
            outputs = staging / "validation"
            staged_models = staging / "models"
            outputs.mkdir()
            registry = []
            for fold, held_in_train in sizes.items():
                fitting = training.where(F.col("fold") != fold)
                fold_validation = training.where(F.col("fold") == fold)
                fitting_counts = tuple(counts[i] - held_in_train[i] for i in (0, 1))
                for item, model, parameters in fit_candidates(fitting, candidates, fitting_counts, seed):
                    score_candidate(
                        fold_validation, item.candidate_id, model=model,
                        constant_probability=parameters.get("constant_probability"),
                    ).write.mode("append").parquet(spark_path(outputs / "oof"))
                    print(f"Completed out-of-fold scores for {item.candidate_id}, fold {fold}", flush=True)

            for item, model, parameters in fit_candidates(training, candidates, counts, seed):
                metadata = {
                    "candidate_id": item.candidate_id,
                    "family": item.family,
                    "feature_set": item.feature_set,
                    "weighted": item.weighted,
                    "scaled": item.scale,
                    "parameters": parameters,
                    "model_version": versions.get(item.candidate_id),
                }
                if model is not None:
                    version = versions[item.candidate_id]
                    reloaded = save_model(model, staged_models / version, version, {
                        **metadata, "seed": seed, "spark_version": spark.version, "train_rows": sum(counts),
                    })
                    metadata["reload_check"] = verify_model_reload(model, reloaded, validation, item)
                    model = reloaded
                score_candidate(
                    validation, item.candidate_id, model=model,
                    constant_probability=parameters.get("constant_probability"),
                ).write.mode("append").parquet(spark_path(outputs / "validation"))
                registry.append(metadata)
                print(f"Saved validation scores for {item.candidate_id}", flush=True)

            summary = validate_score_coverage(
                spark.read.parquet(spark_path(outputs / "oof")),
                spark.read.parquet(spark_path(outputs / "validation")),
                sizes, validation_rows, wanted,
            )
            report = {
                "run_id": run_id,
                "seed": seed,
                "spark_version": spark.version,
                "fit_rows": sum(counts),
                "fit_failures": counts[1],
                "training_folds": {fold: {"rows": sum(row), "failures": row[1]} for fold, row in sizes.items()},
                "validation": summary,
            }
            write_json(outputs / "registry.json", {
                "run_id": run_id, "split_root": str(split_root), "candidates": registry,
            })
            write_json(outputs / "comparison.json", report)

            promoted = []
            try:
                for version in versions.values():
                    target = model_root / version
                    (staged_models / version).rename(target)
                    promoted.append(target)
                outputs.rename(validation_root)
            except OSError:
                for path in promoted:
                    shutil.rmtree(path)
                raise
    finally:
        training.unpersist()
        validation.unpersist()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", default="artifacts/splits")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--run-id", default="assigned-v4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", nargs="+", choices=[item.candidate_id for item in CANDIDATES])
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    spark = spark_session("Predictive Maintenance snapshot training", args.master, shuffle_partitions=4)
    spark.sparkContext.setLogLevel("WARN")
    try:
        result = train_models(
            spark, args.split_root, args.artifacts, run_id=args.run_id,
            seed=args.seed, candidate_ids=args.candidates,
        )
        print(f"Completed {len(result['validation'])} candidates for {args.run_id}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
