# Architecture decisions

## Deployment and storage

Use a separate Git repository for project code. Launch Spark locally with `local[2]` for development, and verify the same data path and model on HDFS. The demonstration targets single-host pseudo-distributed HDFS and Spark standalone workers. Any multi-host run is optional and must report actual host and executor participation.

## Dataset and prediction target

Verify the lecturer's Kaggle source before selecting the prediction target. Genuine timestamps, equipment IDs, and failure histories are required to evaluate predictive lead time. If the records are snapshots, use same-row labels and a deterministic stratified split. Simulated replay time measures servicing behavior and is recorded separately from source time.

## Batch and streaming consistency

The replay emits typed, label-free records. The same persisted Spark ML pipeline and the same positive-class threshold score batch and streaming input. Durable prediction and notification records use stable event and model identifiers. The demonstration uses a local operator inbox with a checkpointed micro-batch stream.

## Release workflow

The phase branches merge into `main` under manager review. Packaging owns the main notebook. Report figures and numeric claims must come from executed runs. Independent QA must check the staged release before it is approved.

