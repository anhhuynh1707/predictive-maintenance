"""Matched, local Spark ML versus scikit-learn logistic-regression timing experiment.

Input preparation is shared and deliberately outside engine timings. The
100,000-row fixture repeats each assigned snapshot within its original split;
it is a systems workload, not new evidence of model quality.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from deployment.platform_utils import configure_spark_environment, spark_path


SENSORS = (
    "air_temperature_k", "process_temperature_k", "rotational_speed_rpm",
    "torque_nm", "tool_wear_min",
)
SPLITS = ("train", "validation", "test")
ENGINES = ("spark", "sklearn")
EXPECTED_ROWS = {"train": 7000, "validation": 1500, "test": 1500}
MAX_ITER = 100
TOLERANCE = 1e-6


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def ordered_snapshots(partitions: dict) -> dict:
    """Validate split exclusivity and fit/score row identity, without resampling."""
    if set(partitions) != set(SPLITS):
        raise ValueError("Supply exactly the historical train, validation, and test splits")
    ordered = {}
    seen = set()
    for split in SPLITS:
        rows = sorted(partitions[split], key=lambda row: row["event_id"])
        counts = {0: 0, 1: 0}
        for row in rows:
            event_id = row["event_id"]
            label = row["label"]
            if not isinstance(event_id, str) or not event_id or event_id in seen:
                raise ValueError("Every source event ID must be unique across historical splits")
            if label not in counts:
                raise ValueError("Expected binary labels")
            if row.get("split", split) != split:
                raise ValueError("Incorrect split membership")
            counts[label] += 1
            seen.add(event_id)
        if min(counts.values()) == 0:
            raise ValueError(f"Both binary classes are required in split {split}")
        ordered[split] = rows
    return ordered


def _numeric_matrix(rows):
    import numpy as np

    values = np.asarray([[row[col] if row[col] is not None else np.nan
                          for col in SENSORS] for row in rows], dtype=np.float64)
    if not np.all(np.isfinite(values) | np.isnan(values)):
        raise ValueError("Nonfinite sensor values other than missing NaN are invalid")
    return values


def shared_feature_matrix(partitions: dict) -> tuple[dict, dict]:
    """One train-fitted transformation for both engines, independent of their solvers.

    Raw sensors are defined by the project's existing raw-feature contract.
    This experiment uses exact training medians and sample standard deviations
    (ddof=1), plus alphabetic train-only one-hot categories and an unknown
    bucket. No features from the historical target/IDs are supplied to a model.
    """
    import numpy as np

    partitions = ordered_snapshots(partitions)
    train_numeric = _numeric_matrix(partitions["train"])
    if np.any(np.all(np.isnan(train_numeric), axis=0)):
        raise ValueError("A train-only numeric feature is entirely missing")
    medians = np.nanmedian(train_numeric, axis=0)
    categories = sorted({row["product_type"] for row in partitions["train"]
                         if row["product_type"] is not None})
    category_index = {name: index for index, name in enumerate(categories)}

    def unscaled(rows):
        numeric = _numeric_matrix(rows)
        numeric = np.where(np.isnan(numeric), medians, numeric)
        one_hot = np.zeros((len(rows), len(categories) + 1))
        for i, row in enumerate(rows):
            one_hot[i, category_index.get(row["product_type"], len(categories))] = 1.0
        return np.column_stack([numeric, one_hot])

    train = unscaled(partitions["train"])
    means = train.mean(axis=0)
    stds = train.std(axis=0, ddof=1)
    denominator = np.where(stds == 0.0, 1.0, stds)
    feature_names = [*SENSORS, *(f"product_type={value}" for value in categories),
                     "product_type=<unknown>"]
    prepared = {}
    for split, rows in partitions.items():
        matrix = (unscaled(rows) - means) / denominator
        # Spark's StandardScaler maps zero-variance columns to zero.
        matrix[:, stds == 0.0] = 0.0
        prepared[split] = (rows, matrix)
    metadata = {
        "preprocessing": "assigned raw sensors; exact train median; alphabetic train-only one-hot plus unknown; sample mean/std fitted on train",
        "fit_split": "train",
        "feature_names": feature_names,
        "sensor_medians": medians.tolist(),
        "train_categories": categories,
        "train_means": means.tolist(),
        "train_sample_stds": stds.tolist(),
        "constant_column_policy": "zero-variance features map to zero for every split",
        "excluded": ["event_id", "source_udi", "product_id", "split", "fold", "label", "failure-mode flags"],
        "split_counts": {split: {"rows": len(rows),
                                 "positives": sum(int(row["label"]) for row in rows)}
                         for split, rows in partitions.items()},
        "source_membership_sha256": hashlib.sha256(
            "\n".join(f"{split}:{row['event_id']}:{int(row['label'])}"
                      for split, rows in partitions.items() for row in rows).encode()
        ).hexdigest(),
    }
    return prepared, metadata


def materialize_fixture(prepared: dict, destination: Path, repeats: int) -> dict:
    """Write identical CSV model input for both engines with stable replicated IDs."""
    if repeats < 1:
        raise ValueError("Repeat count must be positive")
    if destination.exists():
        raise FileExistsError(f"Choose a new fixture directory: {destination}")
    destination.mkdir(parents=True)
    width = prepared["train"][1].shape[1]
    feature_columns = [f"f{i}" for i in range(width)]
    metadata = {"replication_factor": repeats, "feature_columns": feature_columns, "files": {}}
    for partition, splits in (("train", ("train",)), ("score", ("validation", "test"))):
        path = destination / f"{partition}.csv"
        count = 0
        class_counts = {0: 0, 1: 0}
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["fixture_id", "source_event_id", "split", "label", *feature_columns])
            for repeat in range(repeats):
                for split in splits:
                    rows, matrix = prepared[split]
                    for row, features in zip(rows, matrix, strict=True):
                        event_id = row["event_id"]
                        label = int(row["label"])
                        writer.writerow([f"{repeat}:{event_id}", event_id, split, label, *features])
                        count += 1
                        class_counts[label] += 1
        metadata["files"][partition] = {
            "path": path.name, "rows": count, "class_counts": class_counts,
            "bytes": path.stat().st_size, "sha256": file_sha256(path),
        }
    metadata["rows"] = sum(record["rows"] for record in metadata["files"].values())
    metadata["workload_kind"] = (
        "original assigned snapshots (timing only)" if repeats == 1
        else "replicated systems workload; source labels not new quality evidence"
    )
    return metadata


def prepare_fixtures(split_root: Path, destination: Path, sizes: list[int], *, raw: Path) -> dict:
    from deployment.dataset_provenance import verify_snapshot_provenance
    from deployment.parquet_rows import read_local_parquet_rows

    if destination.exists():
        raise FileExistsError(f"Choose a new fixture root: {destination}")
    start = time.perf_counter()
    split_manifest = split_root / "manifest.json"
    reference = json.loads(split_manifest.read_text())
    partitions = ordered_snapshots({
        name: list(read_local_parquet_rows(split_root / name)) for name in SPLITS
    })
    counts = {name: len(rows) for name, rows in partitions.items()}
    if counts != EXPECTED_ROWS:
        raise ValueError(f"Expected the assigned historical cohort {EXPECTED_ROWS}, got {counts}")

    # Reconcile frozen split/fold membership and every accepted source value before
    # applying any training-fitted features; counts alone cannot establish identity.
    if (reference.get("seed"), reference.get("num_folds"), reference.get("assignments")) != (42, 3, "assignments"):
        raise ValueError("Expected the released seed-42, three-fold split manifest")
    provenance = verify_snapshot_provenance(
        partitions, read_local_parquet_rows(split_root / "assignments"), raw,
    )
    for name, rows in partitions.items():
        summary = reference["splits"][name]
        positives = sum(int(row["label"]) for row in rows)
        if (summary["rows"], summary["failure"]) != (len(rows), positives):
            raise ValueError(f"Split manifest mismatch: {name}")
    prepared, metadata = shared_feature_matrix(partitions)
    read_and_preprocess = time.perf_counter() - start
    if not sizes or len(set(sizes)) != len(sizes) or any(
        size not in {10_000, 100_000, 1_000_000} for size in sizes
    ):
        raise ValueError("Choose unique fixture sizes among 10000, 100000, and 1000000")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "git_commit": git_commit(), "raw_csv_sha256": provenance["raw_csv_sha256"],
        "snapshot_provenance": provenance,
        "split_manifest_sha256": file_sha256(split_manifest),
        "split_root": str(split_root.resolve()),
        "split_seed": reference["seed"], "shared_features": metadata,
        "shared_read_preprocess_seconds": read_and_preprocess, "fixtures": {},
    }
    with TemporaryDirectory(dir=destination.parent, prefix=".engine-fixtures-") as tmp:
        staging = Path(tmp) / destination.name
        staging.mkdir()
        for size in sizes:
            started = time.perf_counter()
            record = materialize_fixture(prepared, staging / str(size), size // 10_000)
            record["shared_export_seconds"] = time.perf_counter() - started
            manifest["fixtures"][str(size)] = record
        write_json(staging / "manifest.json", manifest)
        staging.rename(destination)
    return manifest


def load_fixture(root: Path, size: int) -> dict:
    record = json.loads((root / "manifest.json").read_text())["fixtures"][str(size)]
    for partition in ("train", "score"):
        file = record["files"][partition]
        path = root / str(size) / file["path"]
        if file_sha256(path) != file["sha256"]:
            raise ValueError(f"Fixture checksum mismatch: {path}")
    if record["rows"] != size:
        raise ValueError("Fixture row count differs from selected size")
    return record


def host_metadata() -> dict:
    import psutil

    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, check=False,
        )
        cpu = result.stdout.strip() or cpu
    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(), "cpu": cpu,
        "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
        "ram_bytes": memory.total, "available_ram_bytes_at_launch": memory.available,
        "python": sys.version, "python_executable": sys.executable,
        "one_host_local_only": True,
    }


def worker_sklearn(fixtures: Path, feature_columns: list[str], threads: int, warm_runs: int) -> dict:
    begin = time.perf_counter()
    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_info, threadpool_limits

    settings = {"solver": "lbfgs", "penalty": None, "fit_intercept": True,
                "max_iter": MAX_ITER, "tol": TOLERANCE, "random_state": 42}
    startup = time.perf_counter() - begin
    runs = []
    with threadpool_limits(limits=threads):
        for iteration in range(warm_runs + 1):
            start = time.perf_counter()
            train = pd.read_csv(fixtures / "train.csv", usecols=["label", *feature_columns],
                                float_precision="round_trip")
            score = pd.read_csv(fixtures / "score.csv", usecols=feature_columns,
                                float_precision="round_trip")
            x_train = train[feature_columns].to_numpy(dtype=np.float64)
            y_train = train["label"].to_numpy()
            x_score = score[feature_columns].to_numpy(dtype=np.float64)
            io_seconds = time.perf_counter() - start

            start = time.perf_counter()
            model = LogisticRegression(**settings).fit(x_train, y_train)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            probabilities = model.predict_proba(x_score)[:, list(model.classes_).index(1)]
            aggregate = float(probabilities.sum())
            score_seconds = time.perf_counter() - start
            runs.append({
                "phase": "cold" if iteration == 0 else "warm",
                "io_seconds": io_seconds, "fit_seconds": fit_seconds,
                "score_seconds": score_seconds, "train_rows": len(y_train),
                "scored_rows": len(probabilities), "score_sum": aggregate,
                "iterations": int(model.n_iter_[0]),
                "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            })
        pools = threadpool_info()
    return {"engine": "sklearn", "version": sklearn.__version__, "topology": {
        "physical_hosts": 1, "process": "single Python process",
        "thread_pool_limit": threads, "thread_pools": pools,
    }, "solver": settings, "startup_seconds": startup, "runs": runs}


def worker_spark(fixtures: Path, feature_columns: list[str], threads: int, warm_runs: int) -> dict:
    begin = time.perf_counter()
    import pyspark
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import SparkSession, functions as F
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    master = f"local[{threads}]"
    configure_spark_environment()
    spark = (SparkSession.builder.master(master).appName("PredictiveMaintenanceEngineComparison")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", threads)
             .config("spark.default.parallelism", threads)
             .config("spark.driver.memory", "1g")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    # Force JVM readiness separately; the first fixture workload starts afterward.
    spark.range(1).count()
    startup = time.perf_counter() - begin
    settings = {"family": "binomial", "elasticNetParam": 0.0, "regParam": 0.0,
                "fitIntercept": True, "standardization": False, "maxIter": MAX_ITER,
                "tol": TOLERANCE}
    schema = StructType([StructField(name, StringType())
                         for name in ("fixture_id", "source_event_id", "split")] +
                        [StructField("label", DoubleType())] +
                        [StructField(name, DoubleType()) for name in feature_columns])
    assembler = VectorAssembler(inputCols=feature_columns, outputCol="features")

    def materialize(path, include_label):
        frame = spark.read.csv(spark_path(path), header=True, schema=schema, mode="FAILFAST")
        columns = ["label", "features"] if include_label else ["features"]
        frame = assembler.transform(frame).select(*columns).cache()
        count = frame.count()
        return frame, count

    runs = []
    try:
        for iteration in range(warm_runs + 1):
            start = time.perf_counter()
            train, train_rows = materialize(fixtures / "train.csv", True)
            score, score_rows = materialize(fixtures / "score.csv", False)
            io_seconds = time.perf_counter() - start
            try:
                start = time.perf_counter()
                model = LogisticRegression(featuresCol="features", labelCol="label",
                                           **settings).fit(train)
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                stats = model.transform(score).select(
                    vector_to_array("probability")[1].alias("positive")
                ).agg(F.count("positive").alias("n"), F.sum("positive").alias("total")).first()
                score_seconds = time.perf_counter() - start
                if stats.n != score_rows:
                    raise ValueError("Spark output count does not match scoring inputs")
                runs.append({
                    "phase": "cold" if iteration == 0 else "warm",
                    "io_seconds": io_seconds, "fit_seconds": fit_seconds,
                    "score_seconds": score_seconds, "train_rows": train_rows,
                    "scored_rows": stats.n, "score_sum": float(stats.total),
                    "iterations": int(model.summary.totalIterations),
                    "coefficients": model.coefficients.toArray().tolist(),
                    "intercept": float(model.intercept),
                })
            finally:
                train.unpersist(blocking=True)
                score.unpersist(blocking=True)
        return {"engine": "spark", "version": pyspark.__version__, "topology": {
            "physical_hosts": 1, "master": spark.sparkContext.master,
            "application_id": spark.sparkContext.applicationId,
            "worker_processes": 0, "executor_JVMs": 1,
            "executor_id": "driver (local mode)", "task_slots": threads,
            "spark_configuration": dict(spark.sparkContext.getConf().getAll()),
        }, "solver": {**settings, "algorithm": "Spark ML logistic regression (binomial; no penalty)"},
            "startup_seconds": startup, "runs": runs}
    finally:
        spark.stop()


def monitor_process(command: list[str], environment: dict, log: Path, timeout: float) -> dict:
    """Sample concurrent process-tree RSS and CPU including the local Spark JVM.

    Summed RSS is not unique/proportional memory; shared pages may count twice.
    CPU totals are lower-bound observations (short-lived children can be missed).
    """
    import psutil

    began = time.perf_counter()
    peak_rss = None
    cpu_samples = {}
    tree_access_limited = False
    observations = 0
    timed_out = False
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command, env=environment, stdout=output, stderr=subprocess.STDOUT)
        root = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                children = root.children(recursive=True)
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                children = []
                tree_access_limited = True
            total_rss = 0
            rss_observed = False
            for child in [root, *children]:
                try:
                    total_rss += child.memory_info().rss
                    rss_observed = True
                    cpu = child.cpu_times()
                    key = (child.pid, child.create_time())
                    cpu_samples[key] = max(cpu_samples.get(key, 0.0), cpu.user + cpu.system)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                    tree_access_limited = True
                    continue
            if rss_observed:
                peak_rss = max(peak_rss or 0, total_rss)
            observations += 1
            if time.perf_counter() - began > timeout:
                timed_out = True
                for child in reversed(children):
                    try:
                        child.terminate()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    for child in reversed(children):
                        try:
                            child.kill()
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    process.kill()
                break
            time.sleep(0.05)
        returncode = process.wait()
    return {
        "returncode": returncode, "timed_out": timed_out,
        "process_wall_seconds": time.perf_counter() - began,
        "peak_process_tree_rss_bytes": peak_rss,
        "sampled_process_tree_cpu_seconds_lower_bound": sum(cpu_samples.values()) if cpu_samples else None,
        "process_tree_access_limited": tree_access_limited,
        "resource_samples": observations, "resource_sample_interval_seconds": 0.05,
    }


def spread(values) -> dict:
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def summarize_trials(trials: list[dict]) -> dict:
    result = {"cold_startup_seconds": spread(t["startup_seconds"] for t in trials)}
    for phase in ("cold", "warm"):
        runs = [run for trial in trials for run in trial["runs"] if run["phase"] == phase]
        result[phase] = {
            field: spread(run[field] for run in runs)
            for field in ("io_seconds", "fit_seconds", "score_seconds")
        }
    result["resources_per_process"] = {
        field: spread(t["resources"][field] for t in trials)
        for field in ("peak_process_tree_rss_bytes", "sampled_process_tree_cpu_seconds_lower_bound",
                      "process_wall_seconds")
    }
    return result


def run_comparison(fixture_root: Path, output: Path, sizes: list[int], threads: int,
                   repetitions: int, warm_runs: int, timeout: float) -> tuple[dict, bool]:
    if threads < 1 or repetitions < 2 or warm_runs < 1 or timeout <= 0:
        raise ValueError("Use positive threads/warm runs/timeout and at least two fresh-process trials")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not sizes or len(sizes) != len(set(sizes)):
        raise ValueError("Choose distinct benchmark sizes")
    records = {size: load_fixture(fixture_root, size) for size in sizes}
    output.mkdir(parents=True)
    env = {**os.environ, "SPARK_LOCAL_IP": "127.0.0.1",
           **{var: str(threads) for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                            "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")}}
    report = {
        "experiment": "matched raw-feature logistic regression engine timing; not quality evaluation",
        "git_commit": git_commit(), "host": host_metadata(),
        "fixture_manifest_sha256": file_sha256(fixture_root / "manifest.json"),
        "fixture_root": str(fixture_root.resolve()), "storage": "local CSV files",
        "threads_requested": threads,
        "cpu_limit": "Spark local task slots and sklearn BLAS/thread-pool limit; not OS affinity",
        "repetitions": repetitions, "warm_runs_per_process": warm_runs,
        "timing_definitions": {
            "startup": "fresh engine import and runtime initialization (Spark includes JVM readiness action)",
            "cold": "first complete workload in fresh engine process after startup",
            "warm": "repeat workload in same process; fresh decode/materialize, fit and score",
            "io": "load the same preprocessed CSVs and materialize feature matrices/vectors",
            "fit": "fit logistic regression (unweighted and no penalty) on shared train features",
            "score": "materialize positive-class scores for the combined validation/test cohort and sum them",
            "global_fs_cache": "not cleared; cold describes runtime, not disk-cache state",
            "resources": "sampled peak process-tree RSS (may double-count shared pages); sampled CPU lower bound; access limitations flagged per trial",
        },
        "limitations": [
            "Spark and sklearn solver/stopping implementations differ despite matched feature input and objective.",
            "Both are one-host workloads; no claim of distributed or multi-host speedup.",
            "No benchmark metrics are used to tune the historical holdout.",
            "100k and 1M sizes are replicated systems workloads, not additional labelled observations.",
        ],
        "sizes": {},
    }
    all_complete = True
    for size, record in records.items():
        trials = {engine: [] for engine in ENGINES}
        failures = []
        # Alternate first engine so ordering/OS cache advantages are not systematic.
        for rep in range(repetitions):
            engines = ENGINES if rep % 2 == 0 else ENGINES[::-1]
            for engine in engines:
                prefix = output / f"{size}-{engine}-trial-{rep + 1}"
                child_result = prefix.with_suffix(".json")
                log = prefix.with_suffix(".log")
                result = monitor_process([
                    sys.executable, "-m", "deployment.engine_comparison", "_worker",
                    "--engine", engine, "--fixtures", str((fixture_root / str(size)).resolve()),
                    "--width", str(len(record["feature_columns"])), "--threads", str(threads),
                    "--warm-runs", str(warm_runs), "--result", str(child_result.resolve()),
                ], env, log, timeout)
                if result["returncode"] != 0 or not child_result.is_file():
                    failures.append({"engine": engine, "trial": rep + 1, "log": log.name, **result})
                    continue
                trial = json.loads(child_result.read_text())
                if any((run["train_rows"], run["scored_rows"]) !=
                       (record["files"]["train"]["rows"], record["files"]["score"]["rows"])
                       or not math.isfinite(run["score_sum"]) for run in trial["runs"]):
                    failures.append({"engine": engine, "trial": rep + 1, "log": log.name,
                                     "error": "scoring coverage or finite-score reconciliation failed", **result})
                    continue
                trial.update({"trial": rep + 1, "log": log.name, "resources": result})
                write_json(child_result, trial)
                trials[engine].append(trial)
        complete = all(len(trials[engine]) == repetitions for engine in ENGINES)
        all_complete &= complete
        report["sizes"][str(size)] = {
            "fixture": record, "complete_matched_comparison": complete,
            "measured_results": {engine: summarize_trials(values)
                                 for engine, values in trials.items() if values},
            "raw_trials": trials, "failed_trials": failures,
        }
        # Preserve partial evidence even if a later size cannot complete.
        write_json(output / "results.json", report)
    report["complete_matched_comparison"] = all_complete
    write_json(output / "results.json", report)
    if any(record["measured_results"] for record in report["sizes"].values()):
        plot_comparison(report, output / "engine_comparison.png")
    return report, all_complete


def plot_comparison(report: dict, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for axis, metric in zip(axes, ("io_seconds", "fit_seconds", "score_seconds"), strict=True):
        for engine, color in zip(ENGINES, ("#23768D", "#DD884A"), strict=True):
            sizes, medians, low, high = [], [], [], []
            for size, record in report["sizes"].items():
                engine_data = record["measured_results"].get(engine)
                if not engine_data:
                    continue
                data = engine_data["warm"][metric]
                if data["n"]:
                    sizes.append(int(size))
                    medians.append(data["median"])
                    low.append(data["median"] - data["min"])
                    high.append(data["max"] - data["median"])
            if sizes:
                axis.errorbar(sizes, medians, yerr=[low, high], color=color,
                              marker="o", capsize=4, label=engine)
        axis.set(xscale="log", title=metric.replace("_seconds", "").title(),
                 xlabel="Total fixture rows", ylabel="Elapsed seconds")
        axis.grid(axis="y", alpha=0.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend()
    figure.suptitle("One-host warm-run timing (median and observed min–max)")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Build a shared matrix from the assigned historical splits")
    prepare.add_argument("--split-root", type=Path, default=Path("artifacts/splits"))
    prepare.add_argument("--raw", type=Path, default=Path("data/raw/machine failure.csv"))
    prepare.add_argument("--fixture-root", type=Path, required=True)
    prepare.add_argument("--sizes", nargs="+", type=int, default=[10_000, 100_000])
    run = commands.add_parser("run", help="Benchmark both engines in separate fresh child processes")
    run.add_argument("--fixture-root", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--sizes", nargs="+", type=int, default=[10_000, 100_000])
    run.add_argument("--threads", type=int, default=2)
    run.add_argument("--repetitions", type=int, default=3)
    run.add_argument("--warm-runs", type=int, default=1)
    run.add_argument("--timeout", type=float, default=600)
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--engine", choices=ENGINES, required=True)
    worker.add_argument("--fixtures", type=Path, required=True)
    worker.add_argument("--width", type=int, required=True)
    worker.add_argument("--threads", type=int, required=True)
    worker.add_argument("--warm-runs", type=int, required=True)
    worker.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare_fixtures(args.split_root, args.fixture_root, args.sizes, raw=args.raw)
        print(json.dumps({"fixture_root": str(args.fixture_root),
                          "sizes": list(manifest["fixtures"])}))
        return 0
    if args.command == "run":
        _, complete = run_comparison(args.fixture_root, args.output, args.sizes, args.threads,
                                     args.repetitions, args.warm_runs, args.timeout)
        print(f"Matched comparison {'complete' if complete else 'incomplete'}: {args.output / 'results.json'}")
        return 0 if complete else 1
    function = worker_spark if args.engine == "spark" else worker_sklearn
    result = function(args.fixtures, [f"f{i}" for i in range(args.width)], args.threads, args.warm_runs)
    write_json(args.result, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
