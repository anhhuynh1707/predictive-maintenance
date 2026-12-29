# Predictive Maintenance with PySpark

This project uses the lecturer-assigned [Machine Failure Predictions dataset](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions). A Spark ML pipeline scores sensor records in batch and in a checkpointed Structured Streaming application. The operator view presents scores, threshold crossings, and alert acknowledgements.

## Prepare the environment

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
python -m pytest -q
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

Run all seven code cells to reproduce ingestion, feature engineering, model selection, evaluation, and a bounded streaming demonstration. Results and fitted models are generated locally; no pre-existing model or artifact files are required. The dataset contains snapshot labels, so the replay demonstrates risk scoring and software delivery latency rather than verified advance warning time.

## Run the live application and benchmarks

Follow the [deployment runbook](deployment/README.md) to train the model, run continuous scoring and replay, open the operator dashboard, and reproduce the distributed-storage and performance experiments.

## Source layout

| Path | Purpose |
| --- | --- |
| `predictive_maintenance.ipynb` | End-to-end runnable Spark workflow |
| `deployment/` | Data processing, model training, evaluation, streaming, alerts, benchmarking, and distributed execution |
| `deployment/config/` | Spark, dataset, and HDFS configuration |
| `visualizations/dashboard/` | Operator dashboard HTML, CSS, and JavaScript |
| `tests/` | Automated tests and reproducibility checks |
| `requirements.txt` | Pinned Python dependencies |
