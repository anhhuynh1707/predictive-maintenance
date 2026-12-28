"""Package a verified Predictive Maintenance submission without raw data or local state."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


NOTEBOOK = Path("predictive_maintenance.ipynb")
ARCHIVE_ROOT = Path("predictive-maintenance")
REPORT = Path("report.pdf")
REQUIRED_MODULES = (
    "ingest", "data_quality", "storage", "features", "splitting", "train",
    "models", "model_registry", "evaluate", "threshold", "stream", "replay",
    "alerts", "monitoring", "benchmark", "optimization",
)
REQUIRED_FIGURES = (
    "model_comparison", "precision_recall", "roc_curve", "confusion_matrix",
    "threshold_analysis", "performance_comparison",
)
SOURCE_SUFFIXES = {
    ".css", ".html", ".js", ".md", ".png", ".properties", ".py", ".sh",
    ".svg", ".toml", ".xml", ".yaml", ".yml",
}
SKIP_NAMES = {
    "__pycache__", "artifacts", "checkpoints", "data", "kaggle.json", "runtime",
    "submission",
}
EVIDENCE_AREAS = ("benchmarks", "evaluation", "splits", "verification")


def release_file(root: Path, path: Path, *, allow_empty: bool = False) -> Path:
    """Resolve a package input without accepting links or external files."""
    if not path.is_absolute():
        path = root / path
    path = path.absolute()
    if not path.is_relative_to(root) or ".." in path.parts:
        raise ValueError(f"Archive input lies outside the project: {path}")
    if path.resolve() != path:
        raise ValueError(f"Archive input uses a symbolic link: {path}")
    if not path.is_file() or (not allow_empty and path.stat().st_size == 0):
        raise ValueError(f"Missing or empty submission file: {path.relative_to(root)}")
    return path


def validate_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(notebook, dict) or notebook.get("nbformat") != 4:
        raise ValueError("Expected a Jupyter notebook in nbformat 4")
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if not cells or any(cell.get("execution_count") is None for cell in cells):
        raise ValueError("The submission requires a fully executed notebook")
    if any(
        output.get("output_type") == "error"
        for cell in cells
        for output in cell.get("outputs", ())
    ):
        raise ValueError("The executed notebook contains a cell error")


def build_submission(
    root: Path,
    output: Path,
    notebook: Path = NOTEBOOK,
    model_bundle: Path | None = None,
    evidence: tuple[Path, ...] = (),
) -> Path:
    root = root.resolve()
    notebook_file = release_file(root, notebook)
    validate_notebook(notebook_file)
    report = release_file(root, REPORT)
    with report.open("rb") as stream:
        valid_header = stream.read(5) == b"%PDF-"
        stream.seek(max(report.stat().st_size - 1024, 0))
        if not valid_header or not stream.read().rstrip().endswith(b"%%EOF"):
            raise ValueError(f"Expected a complete PDF report: {REPORT}")

    files = {NOTEBOOK: notebook_file, REPORT: report}
    required = [
        Path("README.md"), Path("requirements.txt"), Path("deployment/README.md"),
        Path("deployment/config/settings.yaml"),
        *(Path("deployment", f"{name}.py") for name in REQUIRED_MODULES),
    ]
    for path in required:
        files[path] = release_file(root, path)
    for name in REQUIRED_FIGURES:
        path = Path("visualizations", f"{name}.png")
        source = release_file(root, path)
        with source.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Expected a PNG figure: {path}")
        files[path] = source

    for directory in ("deployment", "docs", "scripts", "tests", "visualizations"):
        for source in sorted((root / directory).rglob("*")):
            path = source.relative_to(root)
            if any(part.startswith(".") or part in SKIP_NAMES for part in path.parts):
                continue
            if source.is_file() and source.suffix in SOURCE_SUFFIXES:
                files[path] = release_file(root, source, allow_empty=True)
    dashboard = Path("visualizations/dashboard")
    if not any(path.is_relative_to(dashboard) for path in files):
        raise ValueError(f"Missing dashboard files under {dashboard}")

    if model_bundle is not None:
        bundle = root / model_bundle
        model_root = root / "artifacts/models"
        if bundle.resolve() != bundle or not bundle.is_relative_to(model_root):
            raise ValueError("Select a model bundle under artifacts/models")
        if bundle == model_root or not bundle.is_dir():
            raise ValueError("Select the frozen model bundle directory, not all model runs")
        release_file(root, bundle / "manifest.json")
        if not any((bundle / "pipeline" / "metadata").glob("part-*")):
            raise ValueError(f"Spark PipelineModel metadata is missing: {bundle}")
        sources = [
            source for source in bundle.rglob("*")
            if source.is_file()
            and not any(part.startswith(".") for part in source.relative_to(bundle).parts)
            and source.suffix in {"", ".json", ".parquet", ".txt", ".yaml", ".yml"}
            and source.name != "kaggle.json"
        ]
        if not sources:
            raise ValueError(f"Empty frozen model bundle: {bundle}")
        for source in sources:
            files[source.relative_to(root)] = release_file(root, source, allow_empty=True)

    for path in evidence:
        source = release_file(root, path)
        relative = source.relative_to(root)
        if (
            not any(relative.is_relative_to(Path("artifacts", area)) for area in EVIDENCE_AREAS)
            or source.suffix not in {".csv", ".json", ".md", ".png"}
            or source.name == "kaggle.json"
            or any(part.startswith(".") for part in relative.parts)
        ):
            raise ValueError(f"Expected a generated results summary: {relative}")
        files[relative] = source

    output = root / output
    if output.suffix.lower() != ".zip":
        raise ValueError("The submission archive must have a .zip extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for relative, source in sorted(files.items()):
                archive.write(source, arcname=(ARCHIVE_ROOT / relative).as_posix())
        with ZipFile(staged) as archive:
            invalid = archive.testzip()
            if invalid is not None:
                raise ValueError(f"Corrupt archive member: {invalid}")
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--output", type=Path, default=Path("submission/predictive-maintenance.zip"))
    parser.add_argument("--model-bundle", type=Path)
    parser.add_argument("--evidence", action="append", type=Path, default=[])
    args = parser.parse_args()
    try:
        output = build_submission(
            Path.cwd(), args.output, args.notebook, args.model_bundle, tuple(args.evidence),
        )
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Cannot package submission: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
