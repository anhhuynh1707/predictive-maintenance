"""Verify historical snapshot identity from the pinned CSV and frozen assignments.

No Spark session or model dependencies are needed. The calling experiment can
supply only train and validation rows to avoid opening the holdout partition.
The canonical digest covers stable event ID, target, split, and fold for the
released seed-42, 3-fold cohort; regenerated physical Parquet bytes may differ.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping


DATASET_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
RELEASE_ASSIGNMENT_SHA256 = "7f5b515f566955bc22cd070eae5e929eea4ff76d58cf24addabda365fb3cde18"
RELEASE_NUM_FOLDS = 3
SPLITS = ("train", "validation", "test")
RAW_FIELDS = {
    "UDI": ("source_udi", int),
    "Product ID": ("product_id", str),
    "Machine failure": ("label", int),
    "Type": ("product_type", str),
    "Air temperature [K]": ("air_temperature_k", float),
    "Process temperature [K]": ("process_temperature_k", float),
    "Rotational speed [rpm]": ("rotational_speed_rpm", int),
    "Torque [Nm]": ("torque_nm", float),
    "Tool wear [min]": ("tool_wear_min", int),
}


def read_raw_snapshots(path: str | Path) -> dict[str, dict]:
    """Normalize the source exactly as the accepted snapshot schema does."""
    source = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(RAW_FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError("Source CSV is missing required snapshot columns")
        for raw in reader:
            row = {}
            for csv_field, (field, cast) in RAW_FIELDS.items():
                value = raw[csv_field]
                if value is None:
                    raise ValueError(f"Malformed CSV field {csv_field}")
                value = value.strip()
                row[field] = cast(value) if value else None
            if (row["source_udi"] is None or row["source_udi"] <= 0
                    or not row["product_id"] or row["label"] not in (0, 1)):
                raise ValueError("Source CSV contains an invalid snapshot ID or label")
            event_id = f"kaggle-v4:{row['source_udi']}"
            if event_id in source:
                raise ValueError(f"Duplicate source snapshot: {event_id}")
            source[event_id] = row
    if not source:
        raise ValueError("Source CSV has no snapshot rows")
    return source


def assignment_digest(assignments: Mapping[str, tuple[int, str, int | None]]) -> str:
    """Canonical content digest independent of file/partition order and storage bytes."""
    rows = [(event_id, *assignments[event_id]) for event_id in sorted(assignments)]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def verify_snapshot_provenance(
    partitions: Mapping[str, Iterable[Mapping]],
    assignment_rows: Iterable[Mapping],
    raw: str | Path,
    *,
    expected_csv_sha256: str = DATASET_SHA256,
    expected_assignment_sha256: str = RELEASE_ASSIGNMENT_SHA256,
) -> dict:
    """Audit full assigned membership plus raw sensor values of requested cohorts.

    Defaults are pinned release content hashes. Explicit hash overrides support
    isolated unit tests, not a different historical benchmark or split. Only
    requested partitions are examined and each must be an entire cohort.
    """
    if not partitions or not set(partitions) <= set(SPLITS):
        raise ValueError("Supply one or more complete recognized snapshot cohorts")
    raw = Path(raw)
    raw_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    if raw_sha != expected_csv_sha256:
        raise ValueError("Source CSV checksum differs from the verified assigned Kaggle v4 snapshot")
    source = read_raw_snapshots(raw)

    assignments = {}
    for row in assignment_rows:
        event_id = row.get("event_id")
        label, split, fold = row.get("label"), row.get("split"), row.get("fold")
        if event_id not in source or event_id in assignments:
            raise ValueError(f"Unknown or duplicate assigned snapshot: {event_id}")
        if label not in (0, 1) or label != source[event_id]["label"]:
            raise ValueError(f"Assignment label differs from source CSV: {event_id}")
        if (split not in SPLITS
                or (split == "train" and (type(fold) is not int or not 0 <= fold < RELEASE_NUM_FOLDS))
                or (split != "train" and fold is not None)
                or "fold" not in row):
            raise ValueError(f"Invalid split/fold assignment: {event_id}")
        assignments[event_id] = (int(label), split, fold)
    if assignments.keys() != source.keys():
        raise ValueError("Snapshot assignments do not cover the verified source IDs")
    digest = assignment_digest(assignments)
    if digest != expected_assignment_sha256:
        raise ValueError("Assignment content digest differs from the released split/fold membership")

    verified_rows = {}
    for split, rows in partitions.items():
        expected_ids = {event_id for event_id, assignment in assignments.items() if assignment[1] == split}
        seen = set()
        for row in rows:
            event_id = row.get("event_id")
            if event_id not in expected_ids or event_id in seen:
                raise ValueError(f"Invalid or duplicate {split} cohort snapshot: {event_id}")
            if ("split" not in row or "fold" not in row
                    or row["split"] != split or row["fold"] != assignments[event_id][2]):
                raise ValueError(f"Snapshot split/fold differs from assignment: {event_id}")
            for field, value in source[event_id].items():
                if field not in row or row[field] != value:
                    raise ValueError(f"Snapshot field {field} differs from source CSV: {event_id}")
            seen.add(event_id)
        if seen != expected_ids:
            raise ValueError(f"Snapshot IDs do not cover the complete {split} cohort")
        verified_rows[split] = len(seen)
    return {
        "raw_csv_sha256": raw_sha,
        "assignment_content_sha256": digest,
        "assignment_digest_format": "UTF-8 compact JSON of [event_id, integer label, split, fold] rows sorted by event_id",
        "assigned_rows": len(assignments),
        "raw_fields_verified": list(field for field, _ in RAW_FIELDS.values()),
        "verified_cohort_rows": verified_rows,
    }
