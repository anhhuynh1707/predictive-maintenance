# Snapshot splits and cross-validation folds

The experiment uses Kaggle version 4 and the declared binary `Machine failure` label. Each source record has a unique `event_id`. No verified event times or recurring machine identifiers are present.

Within each class, Spark orders events by the hash of `event_id` and seed 42, then by `event_id` to break ties. It assigns the first 70% to training, the next 15% to threshold validation, and the remainder to the test set using rounded class-specific rank boundaries. Training fold numbers cycle through 0, 1, and 2 in that same order. The validation and test sets have null fold assignments. Each partition is stored separately so training can open the train and validation partitions while the test partition remains unused until the model and threshold are frozen.

| Partition | Rows | No failure | Failure | Failure prevalence |
| --- | ---: | ---: | ---: | ---: |
| Train | 7,000 | 6,763 | 237 | 3.386% |
| Threshold validation | 1,500 | 1,449 | 51 | 3.400% |
| Test | 1,500 | 1,449 | 51 | 3.400% |
| All | 10,000 | 9,661 | 339 | 3.390% |

| Train fold | Rows | No failure | Failure |
| --- | ---: | ---: | ---: |
| 0 | 2,334 | 2,255 | 79 |
| 1 | 2,333 | 2,254 | 79 |
| 2 | 2,333 | 2,254 | 79 |

The persisted split root contains `train`, `validation`, `test`, and `assignments` Parquet datasets and `manifest.json`. Assignment rows contain `event_id`, `label`, `split`, and `fold`. The original distribution is preserved. Any training weighting is discussed with model selection and leaves the validation and test labels unchanged.

The Spark verification rebuilds the assignments after repartitioning the source, checks bidirectional equality, verifies the three published partitions against the manifest, and confirms one allocation per source event ID. Use a fresh output path for a new split run.

```bash
python -m deployment.splitting --clean artifacts/data/clean --output artifacts/splits
PYTHONPATH=. python tests/verify_snapshot_split.py --clean artifacts/data/clean \
  --splits artifacts/splits --output artifacts/verification/feature_split.json
```
