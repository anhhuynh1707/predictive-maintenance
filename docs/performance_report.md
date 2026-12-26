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

Use the project Python environment, JDK 17, and the running HDFS service. Use the model version stored in the released alert policy. From the repository root, run the following commands.

```bash
project5_version=assigned-v4-gradient-boosted-trees-weighted
python -m deployment.standalone --workers 2 --logs artifacts/benchmarks/standalone -- \
  python -m deployment.benchmark \
  --source artifacts/splits/test \
  --model "artifacts/models/$project5_version/pipeline" \
  --manifest "artifacts/models/$project5_version/manifest.json" \
  --threshold artifacts/evaluation/threshold.json \
  --storage-root hdfs://127.0.0.1:19000/project5/benchmarks \
  --records 96 --rows-per-file 12 --interval-seconds 0.15 --repetitions 2
```

The complete results go to `artifacts/benchmarks/streaming.json`; the comparison figure goes to `visualizations/performance_comparison.png`. Spark workers and the SQLite driver sink run on one physical host in this demonstration.

## Separate offline skew measurement

The file-scoring path applies row-level inference and has no key-based scoring shuffle to rebalance. An independent synthetic `SortMergeJoin` therefore tests skew mitigation. The fact table has 120,000 rows, and 90% share one lookup key. The baseline partitions by lookup key. The comparison hashes hot-key fact IDs into 16 salt buckets and replicates only the matching dimension row. Both plans use 12 Spark shuffle partitions with automatic broadcast and adaptive coalescing disabled to isolate salting. The terminal action aggregates by key and join partition. The driver verifies exact per-key row counts, sums of source IDs, and sums of transformed values in every run.

The measured Spark 4.0.2 `local[2]` run used one warm-up per strategy and three measured repetitions per strategy. The largest partition dropped from 109,131 to 21,134 rows, from 90.94% to 17.61% of join output. Median longest-task duration was 28 ms unsalted and 30 ms salted. Median terminal action time increased from 108.8 to 218.2 ms. The partition distribution became more even, while extra salt computation and shuffle work did not pay off on this small local workload. The skew timing does not estimate the effect on the streaming service.

```bash
python -m deployment.optimization --rows 120000 --partitions 12 --salts 16 --repetitions 3
```

The per-run partition distributions, output invariance checks, and actual Spark task timings are in `artifacts/benchmarks/skew.json`.
