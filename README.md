# Predictive Maintenance with PySpark

This project uses the lecturer-assigned [Machine Failure Predictions dataset](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions). A Spark ML pipeline scores sensor records in batch and in a checkpointed Structured Streaming application. The operator view presents failure scores, alert cutoff crossings, and alert acknowledgements. The dataset contains same-row failure labels: replay event time is simulated, and software delivery latency is not advance-warning lead time.

## Prepare the environment

See the [team run guide](RUN_GUIDE.md) for a step-by-step setup and experiment walkthrough.

Use Python 3.11 and JDK 17. On Apple Silicon, prefer native ARM64 builds. Clone the repository and run commands from its root directory and set `JAVA_HOME` to the JDK location if your shell does not discover it.

```bash
git clone https://github.com/anhhuynh1707/predictive-maintenance.git
cd predictive-maintenance
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
java -version
python -m pip check
export SPARK_LOCAL_IP=127.0.0.1
python -m pytest -q tests
```

Download the assigned Kaggle archive and extract `machine failure.csv`. The release was designed around Kaggle version 4. A successful checksum check identifies the exact data file even if the latest Kaggle version changes.

```bash
mkdir -p data/raw
curl --fail --location \
  'https://api.kaggle.com/v1/datasets/download/shashanknecrothapa/machine-failure-predictions?datasetVersionNumber=4' \
  --output data/machine-failure-predictions.zip
unzip -n data/machine-failure-predictions.zip 'machine failure.csv' -d data/raw
printf '%s  %s\n' dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e \
  'data/raw/machine failure.csv' | shasum -a 256 -c
```

Use the verified CSV path in `paths.raw_csv` in `deployment/config/settings.yaml`. Keep downloaded data and credentials outside source control. Use local storage while developing and use the HDFS configuration for the distributed-storage demonstration.

## Run the notebook

Open `predictive_maintenance.ipynb` from the project directory in JupyterLab and select the project Python environment. Run the notebook from a fresh kernel. The notebook uses project-relative paths by default. In Colab, clone the repository, change to its root directory, download the CSV there, and install the same dependencies before running the notebook. Any HDFS run requires a reachable HDFS service.

The notebook writes each reproduction to a fresh directory under `artifacts/notebook/`. To use HDFS for ingestion, replay, and checkpoint storage, set `PREDICTIVE_MAINTENANCE_STORAGE_URI` to a reachable HDFS project URI before starting the kernel. `PREDICTIVE_MAINTENANCE_SPARK_MASTER` can override the Spark master. Follow the [deployment runbook](deployment/README.md#distributed-storage-and-spark) to start and verify HDFS first.

Start JupyterLab:

```bash
python -m jupyterlab
```

Run all code cells to reproduce ingestion, feature engineering, baseline model selection, historical holdout evaluation, a frozen-cutoff workload audit, and a bounded streaming demonstration. Results and fitted models are generated locally; no pre-existing model or artifact files are required. The dataset contains snapshot labels, so the replay demonstrates risk scoring and software delivery latency rather than verified advance warning time.

## Run the live application and benchmarks

Follow the [deployment runbook](deployment/README.md) to train the model, run continuous scoring and replay, open the operator dashboard, and reproduce the distributed-storage and performance experiments.

## Additional reproducibility experiments

Run these from the project directory after creating the baseline artifacts with the notebook or [deployment runbook](deployment/README.md). Set `RUN` to the completed run directory (for example, `runtime/demo-prep` or the generated `artifacts/notebook/<run-id>` path); experiment output directories must be new. The commands generate local evidence and do not change or promote the released baseline.

```bash
RUN=runtime/demo-prep
OUT="runtime/improvement/reproduce-$(date +%Y%m%d-%H%M%S)"

# Audit validation and historical holdout at the reproduced run's frozen cutoff.
python -m deployment.workload --artifacts "$RUN" --allow-reproduced-policy --output "$OUT/workload"

# Development-only comparisons (never tune on the historical holdout).
python -m deployment.feature_ablation --split-root "$RUN/splits" --output "$OUT/ablation"
python -m deployment.imbalance_experiment --plan-only --split-root "$RUN/splits" --output "$OUT/imbalance-plan"
python -m deployment.imbalance_experiment --split-root "$RUN/splits" --output "$OUT/imbalance"

# Matched local Spark / scikit-learn timing with shared train-fitted features.
python -m pip install -r requirements-benchmark.txt
python -m deployment.engine_comparison prepare --split-root "$RUN/splits" --fixture-root "$OUT/fixtures"
python -m deployment.engine_comparison run --fixture-root "$OUT/fixtures" --output "$OUT/benchmark" --sizes 10000 100000 --threads 2 --repetitions 3 --warm-runs 1
```

The workload audit reports average precision, alert workload, missed failures, false-positive rates and conditional uncertainty separately for the validation and historical holdout cohorts. Feature ablation and class-imbalance results are exploratory development comparisons, not independent new holdout claims. The benchmark fixtures and development experiments verify the assigned CSV, released split/fold digest, and the original input values before proceeding. The imbalance plan-only option audits exact fold memberships and resampling counts offline; it does not fit models. The 100,000-row replicated fixture is a systems workload, not newly labeled evidence. Benchmark results are valid only when both engines complete on the matched fixtures.

For the original fixed-model recovery experiment, supply the original release artifacts or a reproduced bundle that matches its frozen model, cutoff and historical scores. The offline preflight verifies all historical holdout source rows and reference scores against the pinned historical release, but does not execute the model. The full experiment additionally checks the fitted pipeline against all historical reference scores and alert decisions before replay. It compares uninterrupted replay with a controlled query stop/restart (retained checkpoint, same producer/driver and SQLite inbox); it does not establish abrupt driver-failure recovery.

```bash
# Optional: only when the exact historical release policy and reference scores are available.
MODEL="$RUN/models/assigned-v4-gradient-boosted-trees-weighted"
python -m deployment.recovery_experiment --verify-inputs-only \
  --source "$RUN/splits/test" --reference "$RUN/evaluation/test_predictions" \
  --threshold "$RUN/evaluation/threshold.json" --output "$OUT/recovery-preflight"
python -m deployment.recovery_experiment \
  --source "$RUN/splits/test" --reference "$RUN/evaluation/test_predictions" \
  --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" \
  --threshold "$RUN/evaluation/threshold.json" --output "$OUT/recovery"
```

A conventional local Spark environment must permit its Java gateway and localhost service sockets. Use `--help` on any module for options. If an experiment fails to complete, do not report its partial results as a successful comparison.

## Source layout

| Path | Purpose |
| --- | --- |
| `predictive_maintenance.ipynb` | End-to-end runnable Spark workflow |
| `deployment/` | Data processing, model training, evaluation, streaming, alerts, benchmarking, and distributed execution |
| `deployment/config/` | Spark, dataset, and HDFS configuration |
| `visualizations/dashboard/` | Operator dashboard HTML, CSS, and JavaScript |
| `tests/` | Automated tests and reproducibility checks |
| `requirements.txt` | Pinned Python dependencies |
| `requirements-benchmark.txt` | Optional dependencies for the local engine comparison |
