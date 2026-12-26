# Risk register

| Risk | Consequence | Mitigation | Status |
| --- | --- | --- | --- |
| Access to assigned Kaggle dataset | Label and time semantics, production ingestion, and actual evaluation are unverified | Try the official dataset URL and API, then request the original CSV or archive if inaccessible. Use clearly labeled fixtures for independent development. | Open |
| Runtime availability on Apple M2 with 8 GB RAM | Spark or HDFS may fail startup or competing processes may exhaust memory | Install or locate a native Python 3.11 and JDK 17 in an isolated environment. Use limited cores and heap, sequential fits, and measure worker participation. | Open |
| Same-row label without event history | Forecast horizon and lead time cannot be measured | Profile the original dataset and distinguish snapshot classification, replay timing, and pipeline latency. | Open |
| Rare positive class or label leakage | Model comparison and alert threshold could be misleading | Preserve holdout prevalence, keep preprocessing inside the fold, and exclude outcome flags and future observations. | Open |
| Retried micro-batch | Repeated notifications or partial output | Track stable event and model keys and test replay and checkpoint recovery against the persistent sink. | Open |
| Platform supports fewer concurrent agents than tasks | Some phases wait for upstream work or delegation capacity | Schedule dedicated phase agents in waves and maintain branch ownership. | Managed |

