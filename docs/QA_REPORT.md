# Independent QA report

**Release readiness is pending.** This review covers the pre-release source at `e3d1515`, the assigned data, and the verified storage and split artifacts. The final review requires the frozen model, complete scoring replay, benchmark, notebook, report, and submission archive.

## Acceptance gates

| Gate | Status | Evidence and remaining checks |
| --- | --- | --- |
| 1. Environment and data | PASS | Native ARM64 Python 3.11.14, Java 17.0.21.1, PySpark 4.0.2, and installed dependency compatibility verified independently. The CSV checksum and all 10,000 records matched the data dictionary and the existing local and HDFS artifacts. The target is snapshot classification. |
| 2. Data engineering | PASS | Independently compared every retained field of all 10,000 original records with both local and HDFS Parquet. HDFS audit reports 10,000 accepted and zero quarantined rows. |
| 3. Feature engineering | PASS | Independently verified the approved sensor schema, exact row coverage across disjoint splits, and stratified train-only fold counts. Recomputed assignments after repartitioning and reran leakage, formula, unknown-category, and missing-value checks. |
| 4. Modeling | NOT VERIFIED | Verify all required Spark algorithms, model persistence and reload, and complete train-only cross-validation after integration. |
| 5. Evaluation | PARTIAL | Synthetic threshold, metric, coverage and isolation tests passed. Check the real validation freeze and actual test scores before approval. |
| 6. Streaming | PARTIAL | Three sink unit tests passed. The implementation team recorded a synthetic Spark replay. Independent verification still requires actual frozen-model parity, alert recovery, and dashboard data. |
| 7. Benchmarking | NOT VERIFIED | The existing standalone probe shows executor participation on one host. Streaming throughput and latency need repeatable measurements against fixed inputs and an explained optimization comparison. |
| 8. Packaging | NOT VERIFIED | Verify a clean-kernel notebook, independent deployment commands, PDF accuracy, complete figures and dashboard assets, and the unpacked archive. |
| 9. Independent QA | PARTIAL | Initial source review and independent data checks are complete. Final fixture, integration, packaging and assignment audits remain pending. |

## Defect register

| ID | Severity | Status | Reproduction and release condition |
| --- | --- | --- | --- |
| QA-01 | P3 | Open | The streaming architecture example references `artifacts/holdout.parquet` and an unspecified `artifacts/models/selected` directory. The verified split path is `artifacts/splits/test`. Replace examples with the final actual model, policy, and source paths, then run the documented commands. |
| QA-02 | P2 | Pending integration test | The standalone launcher gives workers 768 MiB each while the stream session uses the Spark executor-memory default unless the launch configuration sets it. The cluster probe explicitly sets a smaller executor heap. The packaged deployment command must configure compatible executor resources and prove a real micro-batch runs on the advertised topology. |

Severity definitions follow the supplied orchestration brief. Missing in-progress deliverables remain unverified rather than being classified as demonstrated defects.
