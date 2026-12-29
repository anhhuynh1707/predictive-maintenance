"""Development-only comparison of four GBT imbalance treatments.

The feature set and GBT parameters are fixed; preprocessing is fit by the
shared runner on the original fitting subset of each fold. Only the subsequent
classifier fitting population/weights vary. Pooled train OOF predictions set
each cutoff, then the original-prevalence validation cohort is scored unchanged.
The released historical holdout and model bundle are not read or promoted.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable

from pyspark.sql import DataFrame, functions as F

from deployment.dataset_provenance import verify_snapshot_provenance
from deployment.feature_ablation import DEFAULT_RAW_PATH, run_development_experiment
from deployment.models import Candidate
from deployment.stream import spark_session


FEATURE_SET = "engineered"
STRATEGIES = ("unweighted", "class-weighted", "oversampled", "undersampled")
IMBALANCE_CANDIDATES = tuple(
    Candidate(strategy, "gradient_boosted_trees", FEATURE_SET, weighted=strategy == "class-weighted")
    for strategy in STRATEGIES
)


def sampling_plan(
    records: Iterable[tuple[str, int]],
    strategy: str,
    seed: int,
    fold: int | None,
) -> tuple[dict[str, int], dict]:
    """Calculate exact integer multiplicities using only allowed fitting IDs.

    Oversampling keeps all events and draws additional minority events with
    replacement up to the majority count. Undersampling retains all minority
    events and uniformly samples a same-size majority subset without replacement.
    Both use sorted ID populations and a SHA-256-derived per-fold PRNG seed, so
    the result is independent of the source dataframe's partition/row order.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown imbalance strategy {strategy!r}")
    labels = {}
    grouped = {0: [], 1: []}
    for event, label in records:
        if not isinstance(event, str) or not event.strip() or event in labels:
            raise ValueError("Fitting events require unique, nonempty string IDs")
        if label not in (0, 1):
            raise ValueError("Fitting events require binary labels")
        labels[event] = int(label)
        grouped[int(label)].append(event)
    if not grouped[0] or not grouped[1]:
        raise ValueError("Both binary classes are required for imbalance comparison")
    for event_ids in grouped.values():
        event_ids.sort()

    counts = {label: len(event_ids) for label, event_ids in grouped.items()}
    multiplicities = dict.fromkeys(sorted(labels), 1)
    fold_token = "final" if fold is None else str(fold)
    seed_material = f"imbalance-v1:{seed}:{fold_token}".encode("utf-8")
    sampling_seed = int.from_bytes(hashlib.sha256(seed_material).digest(), "big")
    rng = random.Random(sampling_seed)
    minority = min(counts, key=lambda klass: (counts[klass], klass))
    majority = 1 - minority
    smaller, larger = counts[minority], counts[majority]

    if strategy == "oversampled":
        for _ in range(larger - smaller):
            chosen = rng.choice(grouped[minority])
            multiplicities[chosen] += 1
    elif strategy == "undersampled":
        kept = set(rng.sample(grouped[majority], smaller))
        for event in grouped[majority]:
            if event not in kept:
                del multiplicities[event]

    after = Counter()
    for event, multiplicity in multiplicities.items():
        after[labels[event]] += multiplicity
    total = sum(counts.values())
    weights = {
        "non_failure": total / (2 * counts[0]) if strategy == "class-weighted" else 1.0,
        "failure": total / (2 * counts[1]) if strategy == "class-weighted" else 1.0,
    }
    plan_hash = hashlib.sha256(
        json.dumps(sorted(multiplicities.items()), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    metadata = {
        "method": strategy,
        "sampling_seed_sha256": f"{sampling_seed:064x}",
        "sampling_plan_sha256": plan_hash,
        "sampling_scope": "original permitted fitting subset only",
        "retained_unique_events": len(multiplicities),
        "duplicated_rows": sum(multiplicities.values()) - len(multiplicities),
        "removed_events": len(labels) - len(multiplicities),
        "target_class_ratio": "1:1 exact" if strategy in ("oversampled", "undersampled") else "natural prevalence",
        "planned_class_counts": {"non_failure": after[0], "failure": after[1]},
        "classifier_class_weights": weights,
        "effective_classifier_weight_mass": {
            "non_failure": after[0] * weights["non_failure"], "failure": after[1] * weights["failure"],
        },
    }
    return multiplicities, metadata


def prepare_imbalance_fitting(
    records: DataFrame, candidate: Candidate, seed: int, fold: int | None,
) -> tuple[DataFrame, dict]:
    """Shared runner callback: join fitting event multiplicities, repeat original rows.

    Only stable IDs and labels are collected (10k-row assigned data); original
    feature rows stay in Spark. The shared runner verifies the sampled records
    are unchanged original fitting rows before training.
    """
    if candidate not in IMBALANCE_CANDIDATES:
        raise ValueError("Imbalance experiment requires a fixed predeclared candidate")
    plan, metadata = sampling_plan(
        ((row.event_id, row.label) for row in records.select("event_id", "label").collect()),
        candidate.candidate_id, seed, fold,
    )
    if candidate.candidate_id in ("unweighted", "class-weighted"):
        return records, metadata

    multiplicities = records.sparkSession.createDataFrame(
        sorted(plan.items()), schema="event_id string, _resample_multiplicity int",
    )
    sampled = (
        records.join(multiplicities, "event_id", "inner")
        .withColumn("_resample_instance", F.explode(F.sequence(F.lit(1), F.col("_resample_multiplicity"))))
        .select(*records.columns)
    )
    return sampled, metadata


def audit_split_plans(
    split_root: Path, output: Path, seed: int, *, raw_path: str | Path = DEFAULT_RAW_PATH,
) -> dict:
    """Offline exact-ID check of the real development split; no model is fit or scored."""
    from deployment.parquet_rows import read_local_parquet_rows

    if output.exists():
        raise FileExistsError(f"Choose an unused output directory: {output}")
    manifest = json.loads((split_root / "manifest.json").read_text())
    train = read_local_parquet_rows(split_root / "train")
    validation = read_local_parquet_rows(split_root / "validation")
    assignments = read_local_parquet_rows(split_root / "assignments")
    provenance = verify_snapshot_provenance(
        {"train": train, "validation": validation}, assignments, raw_path,
    )
    train_ids = {row["event_id"] for row in train}
    validation_ids = {row["event_id"] for row in validation}
    if len(train_ids) != len(train) or len(validation_ids) != len(validation) or train_ids & validation_ids:
        raise ValueError("Development split IDs are not unique and disjoint")
    folds = sorted({row["fold"] for row in train})
    if folds != list(range(manifest["num_folds"])):
        raise ValueError("Training folds disagree with manifest")
    if any(row["split"] != "train" for row in train) or any(
        row["split"] != "validation" or row["fold"] is not None for row in validation
    ):
        raise ValueError("Unexpected split or fold")
    for name, rows in (("train", train), ("validation", validation)):
        observed = Counter(row["label"] for row in rows)
        expected = manifest["splits"][name]
        if observed != {0: expected["non_failure"], 1: expected["failure"]}:
            raise ValueError(f"{name} counts disagree with manifest")
    results = []
    for fold in [*folds, None]:
        allowed = [(row["event_id"], row["label"]) for row in train if row["fold"] != fold]
        if fold is not None:
            held = {row["event_id"] for row in train if row["fold"] == fold}
            actual = Counter(row["label"] for row in train if row["fold"] == fold)
            expected = manifest["train_folds"][str(fold)]
            if actual != {0: expected["non_failure"], 1: expected["failure"]}:
                raise ValueError(f"Fold {fold} label counts disagree with manifest")
        else:
            held = set()
        before = Counter(label for _, label in allowed)
        for strategy in STRATEGIES:
            plan, details = sampling_plan(allowed, strategy, seed, fold)
            if set(plan) & (held | validation_ids):
                raise ValueError("A held-fold or validation event entered the sample plan")
            results.append({
                "fold": fold, "before": {"non_failure": before[0], "failure": before[1]},
                **details, "held_and_validation_ids_excluded": True,
            })
    report = {
        "status": "sampling_plan_only_no_model_fitted",
        "scope": "Offline snapshot provenance and exact development ID-boundary check; no Spark training or performance results",
        "seed": seed, "feature_set": FEATURE_SET,
        "split_manifest_sha256": hashlib.sha256((split_root / "manifest.json").read_bytes()).hexdigest(),
        "snapshot_provenance": provenance,
        "validation_class_counts": {"non_failure": manifest["splits"]["validation"]["non_failure"],
                                    "failure": manifest["splits"]["validation"]["failure"]},
        "validation_rows": len(validation), "training_rows": len(train), "plans": results,
    }
    output.mkdir(parents=True)
    (output / "sampling_plan.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH, help="Pinned Kaggle v4 source CSV used to verify cohort provenance")
    parser.add_argument("--output", type=Path, required=True, help="Unused local output directory")
    parser.add_argument("--experiment-id", default="imbalance-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--master", default="local[2]")
    parser.add_argument("--plan-only", action="store_true", help="Audit actual development IDs and planned counts without fitting or starting Spark")
    args = parser.parse_args()

    if args.plan_only:
        report = audit_split_plans(args.split_root, args.output, args.seed, raw_path=args.raw)
        print(f"Verified {len(report['plans'])} exact fold/final sampling plans; no model trained")
        return

    spark = spark_session("Predictive Maintenance imbalance comparison", args.master, shuffle_partitions=4)
    spark.sparkContext.setLogLevel("WARN")
    try:
        report = run_development_experiment(
            spark, args.split_root, args.output, candidates=IMBALANCE_CANDIDATES,
            experiment_id=args.experiment_id, seed=args.seed, max_false_positive_rate=args.max_fpr,
            prepare_fitting=prepare_imbalance_fitting, raw_path=args.raw,
        )
        print(f"Completed {len(report['candidates'])} strategies: {report['recommended_development_candidate']}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
