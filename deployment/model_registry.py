"""Persist and reload versioned Spark ML pipeline artifacts."""

import json
from pathlib import Path
import re

from pyspark.ml import PipelineModel

from deployment.features import FEATURE_INPUT_SCHEMA
from deployment.models import POSITIVE_CLASS_INDEX
from deployment.platform_utils import spark_path


TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}")


def safe_token(value: str) -> str:
    if not TOKEN.fullmatch(value):
        raise ValueError(f"Expected a short identifier without path separators, got {value!r}")
    return value


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_model(
    model: PipelineModel, model_directory: Path, model_version: str, metadata: dict,
) -> PipelineModel:
    """Store the pipeline and manifest under an unused version directory."""
    if model_directory.name != safe_token(model_version):
        raise ValueError("The artifact directory must be named for its model version")
    model_directory.mkdir(parents=True)
    model.write().save(spark_path(model_directory / "pipeline"))
    write_json(model_directory / "manifest.json", {
        **metadata,
        "model_version": model_version,
        "input_schema": FEATURE_INPUT_SCHEMA.jsonValue(),
        "positive_class_index": POSITIVE_CLASS_INDEX,
    })
    return PipelineModel.load(spark_path(model_directory / "pipeline"))


def load_registered_model(model_root: str | Path, model_version: str) -> PipelineModel:
    directory = Path(model_root).resolve() / safe_token(model_version)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("model_version") != model_version
        or manifest.get("positive_class_index") != POSITIVE_CLASS_INDEX
        or manifest.get("input_schema") != FEATURE_INPUT_SCHEMA.jsonValue()
    ):
        raise ValueError(f"Model manifest disagrees with the scoring contract at {directory}")
    return PipelineModel.load(spark_path(directory / "pipeline"))
