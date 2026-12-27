# Risk register

| Risk | Consequence | Mitigation | Status |
| --- | --- | --- | --- |
| Access to assigned Kaggle dataset | The raw source must be reproducible without redistributing an unknown-license file | Acquired the public Kaggle version 4 archive through the official download API. Record the checksum and provide download instructions. | Resolved |
| Runtime availability on Apple M2 with 8 GB RAM | Spark model fits and concurrent verification can exhaust memory | Verified native Python 3.11, JDK 17, Spark, Jupyter and HDFS. Use limited executor cores and heap, sequential fits, and paced verification. | Managed |
| Same-row label without event history | Forecast horizon and lead time cannot be measured | Verified the missing timestamp and stable equipment ID. Report snapshot classification and measure replay pipeline latency separately. | Managed |
| Rare positive class or label leakage | Model comparison and alert threshold could be misleading | Verified natural prevalence across data splits, fold-only preprocessing, feature invariance to added outcomes, and validation-only threshold selection. Report test FPR alongside the assumed validation target. | Managed |
| Retried micro-batch | Repeated notifications or partial output | Verified replay, exact score parity, checkpoint recovery, and preserved acknowledgement on the full 1,500-record holdout. | Resolved for the demo |
| Platform supports fewer concurrent agents than tasks | Some phases wait for upstream work or delegation capacity | Schedule dedicated phase agents in waves and maintain branch ownership. | Managed |

