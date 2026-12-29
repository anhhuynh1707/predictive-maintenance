import csv
import json

import numpy as np
import pytest

from deployment.engine_comparison import (
    SENSORS, file_sha256, load_fixture, materialize_fixture, ordered_snapshots,
    shared_feature_matrix, spread, summarize_trials,
)


def snapshot(event_id, split, label, product_type, value):
    return {"event_id": event_id, "split": split, "label": label,
            "product_type": product_type, **dict.fromkeys(SENSORS, value)}


def example():
    return {
        "train": [snapshot("a", "train", 0, "L", 1),
                  snapshot("b", "train", 1, "H", 3)],
        "validation": [snapshot("c", "validation", 0, "M", 999),
                       snapshot("d", "validation", 1, None, None)],
        "test": [snapshot("e", "test", 0, "L", 1000),
                 snapshot("f", "test", 1, "H", 1001)],
    }


def test_train_only_transform_is_independent_of_score_cohort():
    splits = example()
    prepared, metadata = shared_feature_matrix(splits)
    assert metadata["fit_split"] == "train"
    assert metadata["sensor_medians"] == [2] * len(SENSORS)
    assert metadata["train_categories"] == ["H", "L"]
    assert "label" in metadata["excluded"]
    training = prepared["train"][1]
    np.testing.assert_allclose(training.mean(axis=0), 0.0)
    np.testing.assert_allclose(training.std(axis=0, ddof=1)[:-1], 1.0)
    # Missing validation sensors use train medians, not score-cohort estimates.
    np.testing.assert_allclose(prepared["validation"][1][1, :len(SENSORS)], 0.0)
    splits["test"][0]["torque_nm"] = 1e8
    changed, revised = shared_feature_matrix(splits)
    np.testing.assert_array_equal(changed["train"][1], training)
    assert revised["sensor_medians"] == metadata["sensor_medians"]
    assert revised["train_means"] == metadata["train_means"]


def test_fixture_replication_retains_exact_split_and_unique_ids(tmp_path):
    prepared, _ = shared_feature_matrix(example())
    root = tmp_path / "fixtures"
    record = materialize_fixture(prepared, root / "12", repeats=2)
    assert record["rows"] == 12
    assert record["files"]["train"]["rows"] == 4
    assert record["files"]["score"]["rows"] == 8
    assert record["files"]["train"]["class_counts"] == {0: 2, 1: 2}
    with (root / "12/train.csv").open() as stream:
        train = list(csv.DictReader(stream))
    with (root / "12/score.csv").open() as stream:
        score = list(csv.DictReader(stream))
    assert len({row["fixture_id"] for row in train + score}) == 12
    assert {row["source_event_id"] for row in train} == {"a", "b"}
    assert {row["source_event_id"] for row in score} == {"c", "d", "e", "f"}
    assert {row["split"] for row in train} == {"train"}
    assert {row["split"] for row in score} == {"validation", "test"}
    assert record["files"]["train"]["sha256"] == file_sha256(root / "12/train.csv")
    (root / "manifest.json").write_text(json.dumps({"fixtures": {"12": record}}))
    assert load_fixture(root, 12)["rows"] == 12
    (root / "12/train.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        load_fixture(root, 12)
    with pytest.raises(FileExistsError):
        materialize_fixture(prepared, root / "12", repeats=2)


def test_rejects_cross_split_membership_or_unusable_training_column():
    partitions = example()
    partitions["test"][0]["event_id"] = "a"
    with pytest.raises(ValueError, match="unique"):
        ordered_snapshots(partitions)
    partitions = example()
    for row in partitions["train"]:
        row["torque_nm"] = None
    with pytest.raises(ValueError, match="entirely missing"):
        shared_feature_matrix(partitions)


def test_trial_summary_exposes_observation_count_and_range():
    def trial(start, fit):
        return {"startup_seconds": start,
                "resources": {"peak_process_tree_rss_bytes": 128,
                              "sampled_process_tree_cpu_seconds_lower_bound": 1,
                              "process_wall_seconds": 4},
                "runs": [{"phase": "cold", "io_seconds": 2, "fit_seconds": fit, "score_seconds": 3},
                         {"phase": "warm", "io_seconds": 1, "fit_seconds": 1, "score_seconds": 2}]}

    summary = summarize_trials([trial(3, 4), trial(5, 8)])
    assert summary["cold_startup_seconds"] == {"n": 2, "median": 4.0, "min": 3, "max": 5}
    assert summary["cold"]["fit_seconds"]["median"] == 6
    assert summary["warm"]["fit_seconds"]["n"] == 2
    assert spread([])["median"] is None


def provenance_fixture(tmp_path):
    from deployment.dataset_provenance import RAW_FIELDS, assignment_digest

    raw = tmp_path / "source.csv"
    splits = {}
    assignments = []
    with raw.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(RAW_FIELDS))
        writer.writeheader()
        for i, name in enumerate(("train", "validation", "test"), start=1):
            splits[name] = []
            for label in (0, 1):
                udi = 2 * i + label
                row = {
                    "event_id": f"kaggle-v4:{udi}", "source_udi": udi,
                    "product_id": f"H{udi}", "label": label, "product_type": "H",
                    "air_temperature_k": 298.1, "process_temperature_k": 308.6,
                    "rotational_speed_rpm": 1500 + udi, "torque_nm": 42.8, "tool_wear_min": udi,
                    "split": name, "fold": label if name == "train" else None,
                }
                writer.writerow({original: row[field] for original, (field, _) in RAW_FIELDS.items()})
                splits[name].append(row)
                assignments.append({key: row[key] for key in ("event_id", "label", "split", "fold")})
    hashes = {
        "expected_csv_sha256": file_sha256(raw),
        "expected_assignment_sha256": assignment_digest({
            row["event_id"]: (row["label"], row["split"], row["fold"]) for row in assignments
        }),
    }
    return raw, splits, assignments, hashes


def test_provenance_verifies_normalized_raw_fields_and_development_only(tmp_path):
    from deployment.dataset_provenance import verify_snapshot_provenance

    raw, partitions, assignments, hashes = provenance_fixture(tmp_path)
    proof = verify_snapshot_provenance(
        {name: partitions[name] for name in ("train", "validation")},
        reversed(assignments), raw, **hashes,
    )
    assert proof["assigned_rows"] == 6
    assert proof["verified_cohort_rows"] == {"train": 2, "validation": 2}
    assert proof["assignment_content_sha256"] == hashes["expected_assignment_sha256"]
    assert proof["raw_csv_sha256"] == hashes["expected_csv_sha256"]
    assert "torque_nm" in proof["raw_fields_verified"]


def test_provenance_rejects_wrong_raw_csv_or_missing_membership(tmp_path):
    from deployment.dataset_provenance import verify_snapshot_provenance

    raw, partitions, assignments, hashes = provenance_fixture(tmp_path)
    with pytest.raises(ValueError, match="do not cover"):
        verify_snapshot_provenance(partitions, assignments[:-1], raw, **hashes)
    with pytest.raises(ValueError, match="complete train cohort"):
        verify_snapshot_provenance({"train": partitions["train"][:-1]}, assignments, raw, **hashes)
    raw.write_bytes(raw.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_snapshot_provenance(partitions, assignments, raw, **hashes)


def test_provenance_rejects_sensor_changes_and_same_label_split_swaps(tmp_path):
    from deployment.dataset_provenance import verify_snapshot_provenance

    raw, partitions, assignments, hashes = provenance_fixture(tmp_path)
    row = partitions["train"][0]
    row["torque_nm"] = 999
    with pytest.raises(ValueError, match="torque_nm differs from source"):
        verify_snapshot_provenance(partitions, assignments, raw, **hashes)
    row["torque_nm"] = 42.8

    # Swapping same-label events preserves counts and class rates but corrupts identity.
    left, right = partitions["train"][0], partitions["validation"][0]
    partitions["train"][0], partitions["validation"][0] = right, left
    right["split"], right["fold"] = "train", 0
    left["split"], left["fold"] = "validation", None
    with pytest.raises(ValueError, match="Invalid or duplicate train cohort"):
        verify_snapshot_provenance(partitions, assignments, raw, **hashes)

    # Even if the assignments are modified to agree, the frozen digest detects it.
    for assignment in assignments:
        if assignment["event_id"] in (left["event_id"], right["event_id"]):
            swapped = left if assignment["event_id"] == left["event_id"] else right
            assignment.update(split=swapped["split"], fold=swapped["fold"])
    with pytest.raises(ValueError, match="Assignment content digest differs"):
        verify_snapshot_provenance(partitions, assignments, raw, **hashes)


def test_provenance_rejects_fold_corruption_even_when_assignment_agrees(tmp_path):
    from deployment.dataset_provenance import verify_snapshot_provenance

    raw, partitions, assignments, hashes = provenance_fixture(tmp_path)
    partitions["train"][0]["fold"] = 2
    with pytest.raises(ValueError, match="split/fold differs"):
        verify_snapshot_provenance({"train": partitions["train"]}, assignments, raw, **hashes)
    assignments[0]["fold"] = 2
    with pytest.raises(ValueError, match="Assignment content digest differs"):
        verify_snapshot_provenance({"train": partitions["train"]}, assignments, raw, **hashes)
