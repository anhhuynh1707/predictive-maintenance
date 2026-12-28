# Predictive Maintenance with PySpark

This project uses the lecturer-assigned [Machine Failure Predictions dataset](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions). A Spark ML pipeline scores sensor records in batch and in a checkpointed Structured Streaming application. The operator view presents scores, threshold crossings, and alert acknowledgements.

## Prepare the environment

Use Python 3.11 and JDK 17. On Apple Silicon, prefer native ARM64 builds. Run commands from the project directory and set `JAVA_HOME` to the JDK location if your shell does not discover it.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
java -version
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

Use the verified CSV path in `paths.raw_csv` in `deployment/config/settings.yaml`. Keep the downloaded archive, raw data, and credentials outside source control and the submission archive. Check source fields, units, and label in [the data dictionary](docs/data_dictionary.md). Use local storage while developing and use the HDFS configuration for the distributed-storage demonstration.

## Run the notebook

Open `predictive_maintenance.ipynb` from the project directory in JupyterLab and select the project Python environment. Run the notebook from a fresh kernel. The notebook uses project-relative paths by default. In Colab, put the extracted project and CSV in the runtime working directory, install the same dependencies, and start with the local-storage configuration. Any HDFS run requires a reachable HDFS service.

The notebook writes each reproduction to a fresh directory under `artifacts/notebook/`. To use HDFS for ingestion, replay, and checkpoint storage, set `PREDICTIVE_MAINTENANCE_STORAGE_URI` to a reachable HDFS project URI before starting the kernel. `PREDICTIVE_MAINTENANCE_SPARK_MASTER` can override the Spark master. Follow the [environment guide](docs/environment_report.md) to start and verify the HDFS service first.

The executed notebook, PDF report, and evaluation and performance figures document the submitted run. Keep them with the project files so the notebook can import the shared application modules. See the [deployment runbook](deployment/README.md) for stream operation, recovery, and rollback.

## Build the submission archive

Run the notebook and generate the PDF and charts before packaging. `--notebook` points to an executed copy if the tracked notebook has its outputs cleared. The report generator reads the recorded release evidence, including the HDFS and repeated benchmark experiments.

```bash
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --output-dir=submission --output=predictive_maintenance_executed.ipynb predictive_maintenance.ipynb
python -m deployment.build_report
python -m deployment.build_submission --notebook submission/predictive_maintenance_executed.ipynb \
  --model-bundle artifacts/models/assigned-v4-gradient-boosted-trees-weighted \
  --evidence artifacts/evaluation/threshold.json \
  --evidence artifacts/evaluation/evaluation.json \
  --evidence artifacts/splits/manifest.json \
  --evidence artifacts/verification/dataset_provenance.json \
  --evidence artifacts/verification/assigned_hdfs_ingestion.json \
  --evidence artifacts/verification/cluster_probe.json \
  --evidence artifacts/verification/release_stream.json \
  --evidence artifacts/verification/independent_release_audit.json \
  --evidence artifacts/benchmarks/streaming.json \
  --evidence artifacts/benchmarks/skew.json
python -m zipfile --test submission/predictive-maintenance.zip
```

The builder requires the executed notebook, final report, pinned requirements, deployment modules and configuration, dashboard, and required figures. It includes source code and documentation. Use `--model-bundle` to include the selected model and its manifest from `artifacts/models/`. When the archive omits fitted weights, recreate them by running the provided training and evaluation workflow against the assigned CSV. Use `--evidence` for individual generated summaries referenced by the report.
