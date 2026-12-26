# Snapshot feature dictionary

Every predictor is observed in the current sensor snapshot or computed solely from its observed measurements. The label is the source's declared same-row machine failure. The data contains no real event timestamps or stable equipment history and cannot measure forecast lead time.

| Approved input | Spark type | Meaning |
| --- | --- | --- |
| `product_type` | string | Product quality category |
| `air_temperature_k` | double | Ambient temperature in kelvin |
| `process_temperature_k` | double | Process temperature in kelvin |
| `rotational_speed_rpm` | integer | Rotational speed in revolutions per minute |
| `torque_nm` | double | Torque in newton-metres |
| `tool_wear_min` | integer | Tool wear in minutes |

The engineered set adds the following quantities to the raw set.

| Feature | Computation | Meaning |
| --- | --- | --- |
| `temperature_difference_k` | process temperature − ambient temperature | Process heating above ambient, in kelvin |
| `mechanical_power_w` | torque × rotational speed × 2π / 60 | Estimated mechanical power in watts |
| `torque_wear_nm_min` | torque × tool wear | Interaction between torque and accumulated wear, in newton-metre minutes |

Compare raw and engineered features on the same development folds. The documented AI4I generation rules use related physical quantities. The ablation measures whether directly exposing those quantities helps on synthetic snapshots. It cannot establish prospective generalization. [UCI AI4I reference](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The Spark pipeline derives physical quantities with a SQL transformer, median-imputes numeric fields, one-hot encodes product type with a distinct unknown category, assembles a `features` vector, and optionally fits standard scaling. These stages are fitted inside each training fold and persisted with the classifier. Batch and streaming inputs use the same approved schema and the saved pipeline.

Exclude `label`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`, identifiers, split assignments, and replay timestamps from predictors. A leakage check compares feature vectors with and without extra outcome, synthetic future-label, and identifier columns. The check also exercises an unseen product category and a missing reading. See `tests/verify_snapshot_split.py`.
