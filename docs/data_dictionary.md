# Assigned dataset and data dictionary

The input is `machine failure.csv` from version 4 of the lecturer's Kaggle dataset. The original file is 522,048 bytes and its SHA-256 is `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`. Save the source under `data/raw/`. The archive also contains `submission.csv`, which has a different schema and is excluded. Kaggle's metadata reports the license as **Unknown**. Obtain the original via Kaggle and keep it outside Git and the submission archive. [Kaggle source](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions)

The CSV has 10,000 records. The declared `Machine failure` label has 339 positives (3.39%) and 9,661 negatives. All 14 fields are present in every record. The file contains 10,000 distinct row IDs, product IDs, and six-field sensor signatures. There are no exact duplicate records.

The project manager also compared the source with the UCI release. After decoding the UCI header as UTF-8 with BOM, all 10,000 row values matched in order. The records represent synthetic AI4I equipment snapshots. All experiments use the assigned Kaggle CSV. [UCI AI4I release](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

| Raw CSV field | Observed values or range | Modeling role |
| --- | --- | --- |
| `UDI` | Integer, 1–10,000, unique | Source record identifier used to derive event ID |
| `Product ID` | String, 10,000 distinct values | Source product reference for audit |
| `Type` | `L` (6,000), `M` (2,997), `H` (1,003) | Categorical feature |
| `Air temperature [K]` | 295.3–304.5 K | Continuous feature |
| `Process temperature [K]` | 305.7–313.8 K | Continuous feature |
| `Rotational speed [rpm]` | Integer, 1,168–2,886 rpm | Continuous measurement |
| `Torque [Nm]` | 3.8–76.6 N·m | Continuous feature |
| `Tool wear [min]` | Integer, 0–253 minutes | Continuous measurement |
| `Machine failure` | 0 or 1 | Binary target |
| `TWF` | 46 positives | Tool-wear failure flag for audit |
| `HDF` | 115 positives | Heat dissipation failure flag for audit |
| `PWF` | 95 positives | Power failure flag for audit |
| `OSF` | 98 positives | Overstrain failure flag for audit |
| `RNF` | 19 positives | Random failure flag for audit |

The five failure-mode flags are outcomes and are excluded from the feature vector. Their logical OR disagrees with the declared target in 27 records. Among these, 18 have a mode flag and a negative target, and 9 have a positive target with no mode flag. The declared target is retained. [AI4I reference and failure mode descriptions](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The verified CSV has no event timestamp or repeated equipment identifier. The project scores the declared failure label from measurements on the same row. Replay timestamps and file publication times are generated for the serving demonstration and can support pipeline-latency measurements. Lead time and equipment-hour alert rates require maintenance history beyond this file.
