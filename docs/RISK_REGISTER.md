# Risk register

| Risk | Consequence | Mitigation | Status |
| --- | --- | --- | --- |
| Access to assigned Kaggle dataset | The raw source must be reproducible without redistributing an unknown-license file | Acquired the public Kaggle version 4 archive through the official download API. Record the checksum and provide download instructions. | Resolved |
| Runtime availability on Apple M2 with 8 GB RAM | Spark or HDFS may fail startup or competing processes may exhaust memory | Install or locate a native Python 3.11 and JDK 17 in an isolated environment. Use limited cores and heap, sequential fits, and measure worker participation. | Open |
| Same-row label without event history | Forecast horizon and lead time cannot be measured | Verified the missing timestamp and stable equipment ID. Report snapshot classification and measure replay pipeline latency separately. | Managed |
| Rare positive class or label leakage | Model comparison and alert threshold could be misleading | Preserve holdout prevalence, keep preprocessing inside the fold, and exclude outcome flags and future observations. | Open |
| Retried micro-batch | Repeated notifications or partial output | Track stable event and model keys and test replay and checkpoint recovery against the persistent sink. | Open |
| Platform supports fewer concurrent agents than tasks | Some phases wait for upstream work or delegation capacity | Schedule dedicated phase agents in waves and maintain branch ownership. | Managed |

