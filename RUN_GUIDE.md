# Step-by-step run guide

The project applies PySpark to the lecturer-assigned Machine Failure Predictions dataset. This guide works from a **source-only clone**: data, models, predictions, plots, SQLite databases and checkpoints are generated locally, not required pre-built downloads.

Use either a local Python environment (recommended for the live dashboard, HDFS and Spark Standalone) or the notebook (suitable for a local Jupyter kernel or a Colab environment that supports the pinned dependencies and Java 17). All commands assume the repository root as the working directory. Do not overwrite existing run directories or commit credentials, downloaded data or generated evidence.

## 1. Set up and check the environment

On macOS/Linux:

```bash
git clone https://github.com/anhhuynh1707/predictive-maintenance.git
cd predictive-maintenance
python3.11 --version
java -version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export SPARK_LOCAL_IP=127.0.0.1
```

Use Python 3.11 and JDK 17. On Apple Silicon, native ARM64 builds are recommended. If necessary, set `JAVA_HOME` to the JDK 17 directory and add `$JAVA_HOME/bin` to `PATH`. For macOS:

```bash
export JAVA_HOME="$(/usr/libexec/java_home -v 17)"
export PATH="$JAVA_HOME/bin:$PATH"
java -version
python -c 'import pyspark; print(pyspark.__version__)'
```

Expected: Java 17, PySpark 4.0.2 and no broken package requirements. On Windows use a compatible Java installation and virtual environment in PowerShell or WSL; the commands below use a POSIX shell. Spark requires a local JVM gateway and local inter-process sockets; restricted sandboxes may prevent it from starting.

Run the source tests and small smoke checks before downloading data:

```bash
python -m pytest -q tests
python -m deployment.smoke_test
PYTHONPATH=. python tests/verify_synthetic_stream.py
```

The full suite should have zero failures and zero errors. An ingestion setup error such as `[JAVA_GATEWAY_EXITED]` or `java.net.SocketException: Operation not permitted` is **not** a passing Spark test. If the sandbox prevents Spark from starting, run the remaining non-Spark tests as a diagnostic only:

```bash
python -m pytest -q tests --ignore=tests/test_ingest_quality.py
```

The smoke test should verify all 3 Parquet rows and clean its temporary probe. The synthetic streaming verifier checks scoring parity, checkpoint identity, duplicate idempotency and acknowledgement persistence; it requires Spark and is not a substitute for the real-data recovery experiment.

## 2. Download and verify the assigned data

The assigned data is Kaggle version 4 of [Machine Failure Predictions](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions). Download only the assigned CSV and verify the exact version:

```bash
mkdir -p data/raw
curl --fail --location \
  'https://api.kaggle.com/v1/datasets/download/shashanknecrothapa/machine-failure-predictions?datasetVersionNumber=4' \
  --output data/machine-failure-predictions.zip
unzip -n data/machine-failure-predictions.zip 'machine failure.csv' -d data/raw
printf '%s  %s\n' dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e \
  'data/raw/machine failure.csv' | shasum -a 256 -c
```

If the archive download requires Kaggle authentication, obtain the file manually while signed in and place it in the same directory; do not store tokens in source control. On Linux, `sha256sum -c` can replace `shasum -a 256 -c`. The expected result is `data/raw/machine failure.csv: OK`. Do not proceed with an incompatible CSV.

## 3. Run the reproducible notebook (one option)

JupyterLab uses the repository's shared `deployment.*` modules; it is not an independent copy of the implementation. Start it from the project directory and select the project's Python kernel:

```bash
python -m jupyterlab predictive_maintenance.ipynb
```

Restart the kernel and run all cells. The notebook creates a fresh `artifacts/notebook/<run-id>/` directory and trains the baseline candidates, freezes the model and cutoff, evaluates the historical holdout, audits alert workload, and runs bounded 64-record replay. Optional existing historical verification summaries are clearly identified as previously recorded evidence.

For command-line execution without modifying the source notebook:

```bash
NB_OUT="runtime/notebook-execution-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$NB_OUT"
python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=1800 \
  --output-dir="$NB_OUT" \
  --output=predictive_maintenance_executed.ipynb \
  predictive_maintenance.ipynb
```

Confirm that every code cell executed and reported no errors. The tracked notebook is intentionally source-only; do not replace it with the executed copy.

### Colab alternative

If using Colab, choose a runtime compatible with Python 3.11 and Java 17, clone the repository, change to the project directory, install `requirements.txt`, obtain the verified CSV under `data/raw/`, then run the repository notebook with that directory as its working directory. For example, run setup in a separate Colab cell:

```python
!git clone https://github.com/anhhuynh1707/predictive-maintenance.git
%cd predictive-maintenance
!python --version
!java -version
%pip install -r requirements.txt
```

Ensure a compatible JVM and Python environment before running the notebook; restart the runtime after dependency installation if required. Download and verify the CSV using the commands from section 2, adapting shell commands to notebook cells. Colab storage is ephemeral: explicitly save any outputs you want to retain. The local live HTTP dashboard, HDFS and standalone worker demos are better suited to a normal local machine; a notebook runtime alone does not imply they have been tested.

## 4. Run the equivalent baseline locally (alternative to the notebook)

Create a fresh run directory. Keep its path for later experiments; on repeat, choose a different path.

```bash
export SPARK_LOCAL_IP=127.0.0.1
export RUN="runtime/baseline-$(date +%Y%m%d-%H%M%S)"
python -m deployment.ingest --source 'data/raw/machine failure.csv' --storage-uri "$RUN/data" --artifacts-dir "$RUN/ingestion"
python -m deployment.splitting --clean "$RUN/data/clean" --output "$RUN/splits"
python -m deployment.train --split-root "$RUN/splits" --artifacts "$RUN" --run-id assigned-v4
python -m deployment.evaluate freeze-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json"
python -m deployment.evaluate test-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json" --split-root "$RUN/splits" --model-root "$RUN/models" --output "$RUN/evaluation/evaluation.json" --predictions "$RUN/evaluation/test_predictions" --figures "$RUN/figures"
```

Verify the split manifest and model version in the frozen policy:

```bash
cat "$RUN/splits/manifest.json"
cat "$RUN/evaluation/threshold.json"
```

The assigned 10,000 rows include 339 failures. The deterministic class-stratified split is 7,000 training rows (237 failures), 1,500 validation rows (51 failures), and 1,500 historical holdout rows (51 failures). Preprocessing and candidate fitting are train-only. The fold and validation metrics select a model and freeze its inclusive alert cutoff under the validation false-positive-rate budget. Evaluation scores the historical holdout after freezing. Do not tune against holdout results.

For the local CLI run above, independently check split determinism and feature leakage guards:

```bash
PYTHONPATH=. python tests/verify_snapshot_split.py --clean "$RUN/data/clean" --splits "$RUN/splits" --output "$RUN/verification/splits.json"
```

The additional metric verifier, `tests/verify_scored_holdout_qa.py`, expects a project-shaped directory containing `artifacts/`. If desired, reproduce the baseline using `RUN=runtime/full-check/artifacts` (choose a fresh parent), then invoke `PYTHONPATH=. python tests/verify_scored_holdout_qa.py runtime/full-check`. It independently recomputes fold AP and held-out score metrics using Spark.

If using the notebook output instead, set `RUN` to the actual generated `artifacts/notebook/<run-id>` path rather than retraining. A source-only clone does not contain a pre-trained model bundle.

## 5. Start and inspect live scoring

Use the same completed `RUN` directory, and choose a fresh shared streaming path (all three terminals must use **exactly the same paths**, with the project environment activated).

```bash
export RUN=runtime/baseline-REPLACE_WITH_YOUR_RUN
export LIVE=runtime/live-demo-REPLACE_WITH_UNIQUE_ID
export MODEL="$RUN/models/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$RUN/evaluation/threshold.json")"
```

Terminal 1 — start the scorer:

```bash
python -m deployment.stream --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" --threshold "$RUN/evaluation/threshold.json" --input "$LIVE/input" --checkpoint "$LIVE/checkpoint" --database "$LIVE/operator.sqlite"
```

Terminal 2 — publish a bounded batch of 64 held-out sensor records:

```bash
python -m deployment.replay --source "$RUN/splits/test" --manifest "$MODEL/manifest.json" --input "$LIVE/input" --limit 64 --rows-per-file 8 --interval-seconds 0.5
```

Terminal 3 — serve the operator dashboard:

```bash
python -m deployment.monitoring --database "$LIVE/operator.sqlite"
```

Open http://127.0.0.1:8765. Confirm progress, the prediction count, alert identities and acknowledgement persistence. The failure score is the model's same-row classification score (not a calibrated probability of a future failure); an alert crosses the inclusive cutoff. Replay event time is simulated. Detection/delivery latency measures the software pipeline, not verified physical warning lead time. The assigned snapshot dataset cannot establish the latter.

Stop the producer first, wait for the last batches to commit, then stop the scorer and dashboard with Ctrl+C. To rehearse graceful checkpoint recovery, restart the scorer using the same model, policy, input, checkpoint and SQLite database and send uniquely identified new records. Use a new input/checkpoint/database for an intentionally new deployment. See [deployment runbook](deployment/README.md) for operator instructions and precise metric definitions.

## 6. Reproduce the additional experiments

Use the same completed baseline directory and a new local evidence directory. Do not reuse an existing experiment output path, including a partially failed run.

```bash
# RUN must identify the actual completed run from section 3 or 4.
export OUT="runtime/improvement/reproduce-$(date +%Y%m%d-%H%M%S)"
```

### T2 — Frozen-cutoff workload

```bash
python -m deployment.workload --raw 'data/raw/machine failure.csv' --artifacts "$RUN" --allow-reproduced-policy --output "$OUT/workload"
```

This audit uses the reproduced run's own frozen policy and separately reconciles the validation and historical holdout predictions. It generates `workload.json`, `workload.csv`, `precision_recall.png` and `confusion_matrix.png`. It can operate on existing local Parquet with Java installed, without starting a Spark session.

For context, the original historical released model `assigned-v4-gradient-boosted-trees-weighted` with cutoff 0.6535234482646377 was independently audited using the original assigned data and locally retained evidence:

| Cohort | AP | Precision | Recall | FPR | Detections | Misses | False alerts | True negatives | False alerts / 1,000 records |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.8606 | 0.4174 | 0.9412 | 4.624% | 48 | 3 | 67 | 1,382 | 44.67 |
| Historical holdout | 0.7628 | 0.3357 | 0.9216 | 6.418% | 47 | 4 | 93 | 1,356 | 62.00 |

Strict historical auditing (omit `--allow-reproduced-policy`) requires the original candidate/model/cutoff and exact semantic score-content hashes for both cohorts, not merely rounded metrics. It is only appropriate when the original evidence or an exactly matching reproduction is available:

```bash
python -m deployment.workload --raw 'data/raw/machine failure.csv' --artifacts "$RUN" --output "$OUT/workload-historical"
```

These are **historical** values, not new Spark training results. The validation-constrained cutoff does not guarantee that FPR stays below 5% in the holdout. The workload audit reports AP bootstrap and conditional binomial uncertainty; neither demonstrates generalization to a new asset or time period.

### T3 — Matched local engine comparison

```bash
python -m pip install -r requirements-benchmark.txt
python -m deployment.engine_comparison prepare --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --fixture-root "$OUT/fixtures"
python -m deployment.engine_comparison run --fixture-root "$OUT/fixtures" --output "$OUT/benchmark" --sizes 10000 100000 --threads 2 --repetitions 3 --warm-runs 1
```

The preparation command produces a shared fixture at 10k rows plus a 100k-row replicated systems workload. Use the same fixed split roles and train-fitted feature transforms for Spark ML and scikit-learn. The larger fixture is not a fresh labeled dataset or independent evidence of model quality. Report timings and metrics only if **both engines** complete on matched fixtures. The run records per-trial artifacts and `results.json`; a failed or incomplete run does not establish a speed comparison.

### T4 and T5 — Feature ablation and class-imbalance experiments

```bash
python -m deployment.feature_ablation --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --output "$OUT/ablation"
python -m deployment.imbalance_experiment --plan-only --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --output "$OUT/imbalance-plan"
python -m deployment.imbalance_experiment --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --output "$OUT/imbalance"
```

Feature ablation compares raw/engineered feature sets on fixed development folds and validation. The imbalance experiment compares unweighted, class-weighted, oversampled and undersampled GBT fitting. All sampling is confined to the permitted training population. Validation keeps natural prevalence; neither experiment evaluates or tunes on historical holdout. Both commands verify the raw CSV and pinned split/fold assignments before using train/validation partitions. These are development-only comparisons, not a new release model. Full runs save `summary.json`, `paired_folds.csv`, `validation_summary.csv`, `development_comparison.png` and `validation_precision_recall.png`.

The offline plan-only check calculates 16 fold/final sampling plans without model fitting or Spark startup and writes `sampling_plan.json`. On the actual assigned partitions, the final unweighted/weighted plans keep 6,763 negatives and 237 positives; oversampling keeps 6,763 of each (with repeated minority events), undersampling keeps 237 of each. Model fitting and validation metrics still require running the full experiment.

### T6 — Controlled query restart (historical fixed model)

This experiment requires the **original historical release model/cutoff and matching holdout reference**, or a local reproduced bundle with identical required reference scores. A different trained model or policy is deliberately rejected. This is a query stop/restart experiment during replay with the same driver, producer, checkpoint and SQLite sink — not a crash test.

```bash
# Use this command only if the completed run matches the historical release.
MODEL="$RUN/models/assigned-v4-gradient-boosted-trees-weighted"
# Verify historical input provenance without starting Spark; does not run the model.
python -m deployment.recovery_experiment --verify-inputs-only \
  --raw 'data/raw/machine failure.csv' \
  --source "$RUN/splits/test" --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" \
  --threshold "$RUN/evaluation/threshold.json" --reference "$RUN/evaluation/test_predictions" \
  --output "$OUT/recovery-preflight"

# Only after preflight succeeds, run the full comparison with a new output path.
python -m deployment.recovery_experiment \
  --raw 'data/raw/machine failure.csv' \
  --source "$RUN/splits/test" --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" \
  --threshold "$RUN/evaluation/threshold.json" --reference "$RUN/evaluation/test_predictions" \
  --output "$OUT/recovery"
```

The offline preflight writes `preflight.json` and authenticates the complete 1,500-row historical reference and matching replay source. A successful preflight status `inputs_verified_model_not_run` is not a recovery pass. The full run also requires the loaded model to match all 1,500 historical scores within 1e-10 with identical alert decisions before replay. Review `recovery.json`, the recorded provenance, replay publications, per-query progress, score/decision parity and alert acknowledgement checks before interpreting timing. If preflight rejects a reproduced bundle, do not bypass it; the ordinary streaming demo in section 5 remains available. A source-only clone does not include the archived original model or evidence.

### T7 — Future early-warning feasibility

There is no verified recurring asset ID linked to observations, failure incidents and repair/maintenance timestamps in the assigned data. Genuine early-warning requires an authorized longitudinal data source, observable prediction times and outcomes, an advance horizon, and leakage-safe chronological/asset-aware evaluation. No genuine lead-time or maintenance savings estimate is claimed or generated by this run guide.

## 7. Additional distributed and baseline benchmark demos

The [deployment runbook](deployment/README.md#distributed-storage-and-spark) contains the HDFS 3.5.0 and Spark Standalone commands. HDFS requires a separately installed Java 17, Maven, and Hadoop distribution; verify that HDFS is running and accessible before switching the storage URI. Ensure the driver and workers can access shared paths. Stop HDFS after the test.

The [performance benchmark section](deployment/README.md#performance-benchmarks) shows the original paired streaming configurations and the synthetic join-skew experiment. They are distinct from the matched local engine comparison in T3. Use a fresh output directory and interpret metrics only after all arms complete with score/decision parity.

## 8. Troubleshooting

| Issue | Recommended check |
|---|---|
| Java gateway exits | Confirm JDK 17, `JAVA_HOME`, local permissions and that localhost socket binds are allowed. |
| `PermissionError: Operation not permitted` from a Jupyter kernel launch | The environment may block localhost ports. Use a conventional local machine or appropriate notebook runtime; do not report that run as complete. |
| Bare pytest collects duplicate archived test modules | Use `python -m pytest -q tests`. |
| CSV fails checksum or schema | Obtain the exact Kaggle v4 CSV; do not force or substitute data. |
| A write fails because a path exists | Select a new baseline/experiment output directory; no overwrite is expected. |
| Dashboard shows no recent activity | Check matching input/checkpoint/database configuration, replay terminal output, scorer progress and local port 8765. |
| Benchmark dependencies unavailable | Install `requirements-benchmark.txt` in the project environment; run `python -m pip check`. Do not compare a single-engine partial result. |
| Recovery experiment rejects its inputs | Check the historical model and immutable cutoff, exact CSV, split/reference provenance. Do not change the acceptance checks to force a pass. |

Use `python -m deployment.<module> --help` for supported CLI options. Keep the source notebook output-free. Run on an environment where explicit Spark/Jupyter permissions allow real execution; neither passing Python-only tests nor an earlier generated plot proves a new Spark run succeeded.
