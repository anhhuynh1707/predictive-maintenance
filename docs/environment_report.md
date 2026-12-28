# Environment and storage verification

| Component | Verified version or result |
| --- | --- |
| Host | macOS on Apple M2, ARM64, 8 GB RAM |
| Python | Native ARM64 Python 3.11.14, isolated virtual environment |
| Java | Eclipse Temurin JDK 17.0.21.1, native ARM64 |
| Spark | PySpark 4.0.2 and Py4J 0.10.9.9, `local[2]` by default |
| Jupyter | JupyterLab 4.4.10, IPython kernel 6.29.5, nbclient 0.10.2 |
| Dependency validation | `python -m pip check` returned `No broken requirements found.` |
| Fresh Jupyter kernel | Executed a Spark range from a `python3` kernel, count 3 |
| Local Parquet | Wrote and reopened 3 typed records through `file:///`. All records matched, including a null value. The probe directory was removed. |
| HDFS Parquet | `DFSAdmin -report` showed 1 live DataNode. Spark wrote and reopened 3 typed records through `hdfs://127.0.0.1:19000`. All records matched, including a null value, and Spark removed the probe. |

The default machine shell had Python 3.13 and no configured JDK. The native Python 3.11 virtual environment and Temurin JDK were installed in an isolated runtime. `SPARK_LOCAL_IP=127.0.0.1` keeps the local Spark driver on loopback. This task runner blocks local server sockets in its default sandbox, so the executed Spark and Jupyter probes used approved loopback execution. [Apache Spark requirements](https://spark.apache.org/docs/4.0.2/api/python/getting_started/install.html)

Reproduce in a shell at the repository root with Java 17 configured and Python 3.11 on the path.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export SPARK_LOCAL_IP=127.0.0.1
python -m deployment.smoke_test
```

The HDFS target is a loopback-only HDFS 3.5.0 NameNode and DataNode with replication factor 1. The supplied launcher uses Java 17, the official Hadoop 3.5.0 binary distribution's HDFS web assets, and the Apache Hadoop server JARs from Maven Central. Maven 3.9.11 resolved the runtime JARs for the verified test. Spark 4.0.2 bundles the Hadoop client version 3.4.1. The configured dataset root is `hdfs://127.0.0.1:19000/project5`. Mac native-library warnings were followed by successful use of the Java implementation. [Apache Hadoop 3.5.0 downloads](https://hadoop.apache.org/releases.html)

```bash
python -m deployment.hdfs install --hadoop-home /path/to/unpacked/hadoop-3.5.0
python -m deployment.hdfs start
python -m deployment.hdfs status
python -m deployment.smoke_test --storage hdfs://127.0.0.1:19000/predictive-maintenance
python -m deployment.hdfs stop
```

Use `--runtime` with each HDFS command to keep state in a different local directory, and `--maven` with `install` when Maven is outside `PATH`. The process logs and data paths are under the HDFS runtime directory. Ordinary stop and start operations preserve the NameNode and DataNode storage. [Apache Hadoop single-node deployment](https://hadoop.apache.org/docs/current/hadoop-project-dist/hadoop-common/SingleCluster.html)

The lecturer's brief asks for distributed storage and gives HDFS and S3 as examples. The team reports its single-host topology and records Spark executor participation separately from the HDFS read-back. Google Colab compatibility is a portability target for the notebook. The verification above used local Jupyter on Apple Silicon.

## Single-host executor verification

A standalone Spark master with two workers wrote and read back 240,000 generated probe rows against the same HDFS service. Spark's application REST API reported 9 and 7 completed tasks for executors 1 and 0 respectively, both on `127.0.0.1`. The probe checked both the row count and the sum of the IDs. This was application `app-20261226220933-0000` on one physical host, with one HDFS DataNode. `artifacts/verification/cluster_probe.json` contains the recorded evidence.
