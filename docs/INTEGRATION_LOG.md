# Integration log

| Date | Change | Evidence |
| --- | --- | --- |
| 2026-12-26 | Verified the complete orchestration instructions, assignment brief, master design, course reference inventory, and current workspace. Initialized a separate repository. | `PROJECT_STATUS.md` and `DATA_AND_MODEL_CONTRACTS.md` track the work and pending gates. |
| 2026-12-26 | Downloaded and profiled the official Kaggle version 4 archive. Released the verified snapshot data contract to downstream work. | Validated ZIP CRCs and CSV SHA-256. Counted 10,000 labeled rows, 339 positives, no blank cells or exact duplicates, and unique row/product IDs. |
| 2026-12-26 | Merged the release scaffold and verified runtime setup and worker registration. | Local Spark `local[2]` returned all three typed Parquet fixture rows. Two standalone workers registered with one core and 768 MiB each. Executor task participation and HDFS remained separate checks. |
| 2026-12-26 | Verified dataset lineage and local ingestion on the assigned data. | All 10,000 parsed records matched the official UCI AI4I reference. Local PySpark Parquet read-back returned 10,000 clean snapshots and zero quarantined rows. |
| 2026-12-26 | Merged the checkpointed stream, operator dashboard, and snapshot ingestion. | Spark ingestion tests covered corrupt, duplicate and conflicting records. Synthetic Spark replay persisted exact batch/stream scores, checkpoint recovery and stable notification keys. |
| 2026-12-26 | Merged the pinned environment and HDFS launcher. Verified full assigned-data HDFS write/read and standalone executor participation. | HDFS returned all 10,000 cleaned input records. A generated 240,000-row HDFS probe returned the expected sum, with two executors completing 16 tasks across one host. |
| 2026-12-26 | Verified local/HDFS data parity and merged features, splits, and freeze code. | Spark `exceptAll` in both directions returned zero differences. Train, validation and test had 7,000, 1,500 and 1,500 records with 237, 51 and 51 failures. Feature vectors were invariant to added outcome fields. |
| 2026-12-26 | Trained ten candidates and connected the persisted logistic baseline to HDFS-backed scoring. | 70,000 out-of-fold scores and 15,000 validation scores. All nine deployable pipelines reloaded. The logistic smoke replay on 32 validation snapshots had zero score difference. |
| 2026-12-27 | Froze the weighted gradient-boosted trees policy and ran full HDFS holdout replay. | `artifacts/verification/release_stream.json` records 1,501 inputs including one duplicate, 1,500 unique scores, zero batch/stream difference, 140 alerts, and preserved acknowledgement and checkpoint identity. |
| 2026-12-27 | Integrated the five held-out family comparisons and evaluation figures. | The selected model caught 47 of 51 failures, with 93 false alerts and PR AUC 0.762799. The threshold stayed fixed even as the false-positive rate increased from validation to test. |

