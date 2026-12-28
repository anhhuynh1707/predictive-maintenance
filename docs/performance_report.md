# Performance measurements

## Scoring replay protocol

`deployment.benchmark` reads a deterministic prefix of the held-out Parquet rows in stable event-ID order. It loads the released `PipelineModel`, input manifest, and alert threshold once. All measured configurations replay the same events, preserve the label-free scoring schema, and require the same coverage, probabilities within `1e-10`, and alert decisions. The file size, target interval, source filesystem, and checkpoint filesystem stay fixed. Each run uses a fresh source directory, checkpoint and SQLite database. One warm-up file with distinct event IDs commits before the measured replay begins. Runs alternate configuration order to reduce bias from JVM warm-up or host activity.

| Configuration | Trigger interval | Maximum admitted files per trigger | File scan partition cap |
| --- | ---: | ---: | ---: |
| Baseline | 1,000 ms | 1 | 16 MiB |
| Faster trigger | 250 ms | 1 | 16 MiB |
| More files | 250 ms | 4 | 16 MiB |
| Parallel scan | 250 ms | 4 | 4 MiB |

The file open-cost estimate is 4 MiB and the suggested minimum scan partition count is one in every arm. The smaller cap can distribute admitted files into more scan partitions when multiple small files enter a batch. Record actual Spark tasks alongside the cap because a batch with a single file has little scan work to distribute. [Spark SQL partition tuning](https://spark.apache.org/docs/4.0.2/sql-performance-tuning.html)

The publisher records file visibility immediately after Hadoop's successful atomic rename. The benchmark matches each event ID to the timestamp written at the end of its SQLite sink transaction, immediately before commit. This includes waiting for micro-batch admission, model scoring, and the sink write, with a small gap between the recorded sink timestamp and transaction visibility. Elapsed time begins at the first measured publication and ends at the last measured sink commit marker. Sustained throughput is measured rows divided by that duration. Backlog is the number of published rows still awaiting a sink commit. Spark query progress provides per-batch input rows, input and processing rates, and `triggerExecution` duration. Query job groups and the Spark application REST API record completed tasks by executor and stage. Application-wide task deltas also include Spark work performed by the replay publisher. [Spark monitoring API](https://spark.apache.org/docs/4.0.2/monitoring.html#rest-api)

Use the project Python environment, JDK 17, and the running HDFS service. Use the model version stored in the released alert policy. If starting from the archive, generate the held-out feature rows using the [operator runbook](../deployment/README.md) and pass `runtime/demo-prep/splits/test` as the source. The recorded run used the original `artifacts/splits/test` path shown below.

```bash
model_version=assigned-v4-gradient-boosted-trees-weighted
python -m deployment.standalone --workers 2 --rpc-port 17167 --ui-port 18160 \
  --logs artifacts/benchmarks/standalone -- \
  python -m deployment.benchmark \
  --source artifacts/splits/test \
  --model "artifacts/models/$model_version/pipeline" \
  --manifest "artifacts/models/$model_version/manifest.json" \
  --threshold artifacts/evaluation/threshold.json \
  --storage-root hdfs://127.0.0.1:19000/predictive-maintenance/benchmarks \
  --records 96 --rows-per-file 12 --interval-seconds 0.15 --repetitions 2
```

The complete results go to `artifacts/benchmarks/streaming.json`. The comparison figure goes to `visualizations/performance_comparison.png`. Spark workers and the SQLite driver sink run on one physical host in this demonstration.

## Measured results on the released model

On December 27, Spark 4.0.2 application `app-20261227064414-0000` ran two repetitions of each configuration on the Apple M2 with 8 GB of RAM. Two standalone worker processes with one executor core each used HDFS for the file source and checkpoints. Executors 0 and 1 completed 33 and 22 measured scoring-query tasks respectively, excluding the warm-up and replay publisher. Every run scored all 96 held-out events, generated the same five alerts, and drained its final backlog to zero. The target was 12 rows every 150 ms. Observed publisher rates were 27.17–40.79 rows/s across runs, including the variation in file publication time.

All values below are medians across the two runs per configuration. Input and processing rates summarize Spark's measured micro-batch rates. Sustained rate uses elapsed time from the first file's visibility to the final sink commit marker.

| Configuration | Latency p50 (s) | Latency p95 (s) | Sustained rate (rows/s) | Spark input rate (rows/s) | Spark processing rate (rows/s) | Batch duration p50 (s) | Peak backlog (rows) | Final drain (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3.855 | 7.620 | 9.86 | 10.52 | 9.73 | 1.259 | 78 | 7.620 |
| Faster trigger | 5.010 | 8.308 | 8.72 | 8.30 | 8.28 | 1.450 | 78 | 8.308 |
| More files | 1.385 | 2.085 | 23.65 | 28.57 | 21.15 | 1.349 | 66 | 1.204 |
| Parallel scan | 1.796 | 2.539 | 19.62 | 27.55 | 19.47 | 1.519 | 66 | 1.884 |

For this workload, a 250 ms trigger and four-file admission with the 16 MiB scan cap gave the shortest p95 and highest sustained rate. P95 was 73% lower and sustained throughput was 2.40 times the baseline. The one-file settings needed eight measured batches per run. Raising admissions to four reduced that to three or four batches, sharing batch overhead across more rows. Shrinking the scan cap increased the measured scoring-task count from three or four to eight per run and raised p95 to 2.539 seconds. Shortening the trigger alone also increased latency, with measured batches already taking longer than the shorter trigger interval. The SQLite sink is on the driver and the replay itself contributes to local resource contention. These results describe this one-host workload with eight small files per run.

## Separate offline skew measurement

The file-scoring path applies row-level inference and has no key-based scoring shuffle to rebalance. An independent synthetic `SortMergeJoin` therefore tests skew mitigation. The fact table has 120,000 rows, and 90% share one lookup key. The baseline partitions by lookup key. The comparison hashes hot-key fact IDs into 16 salt buckets and replicates only the matching dimension row. Both plans use 12 Spark shuffle partitions with automatic broadcast and adaptive coalescing disabled to isolate salting. The terminal action aggregates by key and join partition. The driver verifies exact per-key row counts, sums of source IDs, and sums of transformed values in every run.

The measured Spark 4.0.2 `local[2]` run used one warm-up per strategy and three measured repetitions per strategy. The largest partition dropped from 109,131 to 21,134 rows, from 90.94% to 17.61% of join output. Median longest-task duration was 28 ms unsalted and 30 ms salted. Median terminal action time increased from 108.8 to 218.2 ms. The partition distribution became more even, while extra salt computation and shuffle work did not pay off on this small local workload. The skew timing does not estimate the effect on the streaming service.

```bash
python -m deployment.optimization --rows 120000 --partitions 12 --salts 16 --repetitions 3
```

The per-run partition distributions, output invariance checks, and actual Spark task timings are in `artifacts/benchmarks/skew.json`.
