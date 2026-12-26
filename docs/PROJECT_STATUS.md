# Project 5 status

Submission deadline is January 10, 2027. Each phase moves from implementation to review using executed evidence. The release requires the nine acceptance gates in the project instructions.

| Phase | Assigned agent | Status | Started | Completed | Deliverables and tests | Dependencies or outstanding issues | Manager approval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 · Environment and data | `phase0_environment_data` | APPROVED | 2026-12-26 | 2026-12-26 | Native Python 3.11.14, JDK 17, PySpark 4.0.2, and fresh Jupyter kernel verified. Kaggle v4 profiled. Local and HDFS Spark smoke passed. | Rehearse on a fresh release checkout in QA. | Verified runtime, provenance, and actual HDFS evidence. |
| 1 · Ingestion | `phase1_ingestion_cleaning` | APPROVED | 2026-12-26 | 2026-12-26 | Local and HDFS read-back each verified 10,000 clean and zero quarantine rows. Two Spark regression tests passed. | None for assigned-data ingestion. | Verified row counts, quality rules and HDFS audit JSON. |
| 2 · Features and split | `phase2_features_splitting` | IN PROGRESS | 2026-12-26 | | Feature allowlist, deterministic split and train-only folds | Local clean data is available. | Pending |
| 3 · Training | `phase3_model_training` | IN PROGRESS | 2026-12-26 | | Required candidate families, validation predictions, and saved pipelines | Phase 2 split output verified. Feature code review in progress. | Pending |
| 4 · Evaluation | `phase4_evaluation_threshold` | IN PROGRESS | 2026-12-26 | | Scored-row metrics, validation FPR budget, policy freeze, and charts | Phase 3 candidate predictions for actual results. | Pending |
| 5 · Streaming | `phase5_streaming_alerting` | TESTING | 2026-12-26 | | Synthetic Spark parity delta 0.0, checkpoint recovery and deduplication. Three sink tests passed. | Actual held-out scoring and HDFS recovery wait on the frozen model. | Pending |
| 6 · Benchmark | `phase6_benchmark_optimization` | NOT STARTED | | | Repeated latency and throughput runs, worker evidence, and skew experiment | Phase 5 integrated stream | Pending |
| 7 · Packaging | `phase7_packaging_submission` | IN PROGRESS | 2026-12-26 | | Merged release scaffold. Archive structure passed a synthetic fixture check. | Notebook, report, and actual archive depend on integrated evidence. | Pending |
| Independent QA | `independent_testing_qa` | NOT STARTED | | | Tests, gate-by-gate audit, and retest results | Final candidate and actual runtime evidence | Pending |

