"""Read scalar local Parquet artifacts for offline evidence checks, without a Spark session."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess


def read_local_parquet_rows(path: str | Path) -> list[dict]:
    """Return JSON-compatible scalar fields through PySpark's bundled Parquet library.

    Requires JDK 17 (including the Java source launcher) and the pinned PySpark
    installation. This is an offline CPU/filesystem read, not Spark execution.
    Only local Spark-produced flat Parquet files are supported.
    """
    import pyspark

    location = Path(path).resolve()
    files = sorted(location.rglob("*.parquet")) if location.is_dir() else [location]
    if not files or any(not file.is_file() or file.suffix != ".parquet" for file in files):
        raise FileNotFoundError(f"No local Parquet files at {location}")

    jars = Path(pyspark.__file__).resolve().parent / "jars"
    if not jars.is_dir():
        raise FileNotFoundError(f"PySpark bundled JAR directory missing: {jars}")
    java_home = os.environ.get("JAVA_HOME")
    java = str(Path(java_home) / "bin/java") if java_home else shutil.which("java")
    if not java or not Path(java).is_file():
        raise FileNotFoundError("Set JAVA_HOME to JDK 17 or put java on PATH")
    helper = Path(__file__).with_name("ParquetRows.java").resolve()
    try:
        process = subprocess.run(
            [java, "-cp", str(jars / "*"), str(helper), *(str(file) for file in files)],
            check=True, capture_output=True, text=True, encoding="utf-8",
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Offline Parquet reader failed: {exc.stderr.strip()}") from exc
    return [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
