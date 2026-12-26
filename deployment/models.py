"""Classifier definitions and the shared binary scoring contract."""

from dataclasses import dataclass
from typing import Any

from pyspark.ml import PipelineModel
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    MultilayerPerceptronClassifier,
    RandomForestClassifier,
)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

from deployment.features import FEATURE_VECTOR_COL


CLASS_WEIGHT = "_training_class_weight"
POSITIVE_CLASS_INDEX = 1


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    family: str
    feature_set: str
    weighted: bool = False
    scale: bool = False


CANDIDATES = (
    Candidate("majority", "majority", "none"),
    Candidate("logistic-raw", "logistic_regression", "raw"),
    Candidate("logistic-raw-weighted", "logistic_regression", "raw", weighted=True),
    Candidate("logistic-engineered", "logistic_regression", "engineered"),
    Candidate("logistic-engineered-weighted", "logistic_regression", "engineered", weighted=True),
    Candidate("random-forest", "random_forest", "engineered"),
    Candidate("random-forest-weighted", "random_forest", "engineered", weighted=True),
    Candidate("gradient-boosted-trees", "gradient_boosted_trees", "engineered"),
    Candidate("gradient-boosted-trees-weighted", "gradient_boosted_trees", "engineered", weighted=True),
    Candidate("multilayer-perceptron", "multilayer_perceptron", "engineered", scale=True),
)

ESTIMATORS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosted_trees": GBTClassifier,
    "multilayer_perceptron": MultilayerPerceptronClassifier,
}


def build_classifier(candidate: Candidate, seed: int, *, input_size: int | None = None):
    """Return an unfitted Spark estimator and its explicit hyperparameters."""
    parameters: dict[str, Any]
    if candidate.family == "logistic_regression":
        parameters = {"maxIter": 35, "regParam": 0.05, "elasticNetParam": 0.0}
    elif candidate.family == "random_forest":
        parameters = {"numTrees": 24, "maxDepth": 5, "minInstancesPerNode": 6, "seed": seed}
    elif candidate.family == "gradient_boosted_trees":
        parameters = {"maxIter": 14, "maxDepth": 4, "minInstancesPerNode": 6, "seed": seed}
    elif candidate.family == "multilayer_perceptron":
        if input_size is None or input_size < 1:
            raise ValueError("The Spark MLP needs the width of its fitted feature vector")
        parameters = {"layers": [input_size, 12, 6, 2], "maxIter": 45, "seed": seed}
    else:
        raise ValueError(f"No Spark estimator for {candidate.family!r}")
    if candidate.weighted:
        parameters["weightCol"] = CLASS_WEIGHT
    return ESTIMATORS[candidate.family](
        featuresCol=FEATURE_VECTOR_COL, labelCol="label", **parameters,
    ), parameters


def with_balanced_weights(records: DataFrame, class_counts: tuple[int, int]) -> DataFrame:
    """Compute inverse-frequency class weights from the fitting subset only."""
    negatives, positives = class_counts
    if min(negatives, positives) < 1:
        raise ValueError("Balanced weights require both classes in the fitting subset")
    total = negatives + positives
    return records.withColumn(
        CLASS_WEIGHT,
        F.when(F.col("label") == 1.0, F.lit(total / (2 * positives)))
        .otherwise(F.lit(total / (2 * negatives))),
    )


def score_candidate(
    records: DataFrame,
    candidate_id: str,
    *,
    model: PipelineModel | None = None,
    constant_probability: float | None = None,
) -> DataFrame:
    """Return per-event positive-class scores with an optional label and fold."""
    if (model is None) == (constant_probability is None):
        raise ValueError("Pass either a fitted model or a baseline probability")
    if model is None:
        scored = records
        probability = F.lit(constant_probability).cast("double")
    else:
        scored = model.transform(records)
        probability = vector_to_array("probability")[POSITIVE_CLASS_INDEX]

    audit_fields = [field for field in ("fold", "label") if field in records.columns]
    return scored.select(
        F.lit(candidate_id).alias("candidate_id"),
        "event_id",
        *audit_fields,
        probability.alias("probability"),
    )
