from collections import Counter

import pytest

from deployment.imbalance_experiment import (
    FEATURE_SET, IMBALANCE_CANDIDATES, STRATEGIES, sampling_plan,
)


RECORDS = [(f"n{i}", 0) for i in range(24)] + [(f"p{i}", 1) for i in range(4)]


def counts(plan, records=RECORDS):
    labels = dict(records)
    observed = Counter()
    for event, multiplicity in plan.items():
        observed[labels[event]] += multiplicity
    return observed


def test_predeclared_fixed_gbt_candidates():
    assert FEATURE_SET == "engineered"
    assert tuple(item.candidate_id for item in IMBALANCE_CANDIDATES) == STRATEGIES
    assert {(item.family, item.feature_set, item.scale) for item in IMBALANCE_CANDIDATES} == {
        ("gradient_boosted_trees", "engineered", False),
    }
    assert [item.candidate_id for item in IMBALANCE_CANDIDATES if item.weighted] == ["class-weighted"]


@pytest.mark.parametrize("strategy", ["unweighted", "class-weighted"])
def test_identity_strategies_preserve_prevalence_and_event_ids(strategy):
    plan, details = sampling_plan(RECORDS, strategy, 42, 1)
    assert plan == dict.fromkeys(dict(RECORDS), 1)
    assert counts(plan) == {0: 24, 1: 4}
    assert details["removed_events"] == details["duplicated_rows"] == 0
    if strategy == "class-weighted":
        assert details["effective_classifier_weight_mass"] == {"non_failure": 14.0, "failure": 14.0}
    else:
        assert details["classifier_class_weights"] == {"non_failure": 1.0, "failure": 1.0}


def test_oversampling_exact_balance_and_unchanged_majority():
    plan, details = sampling_plan(RECORDS, "oversampled", 42, 1)
    assert set(plan) == set(dict(RECORDS))
    assert all(plan[event] == 1 for event, label in RECORDS if label == 0)
    assert all(plan[event] >= 1 for event, label in RECORDS if label == 1)
    assert counts(plan) == {0: 24, 1: 24}
    assert details["duplicated_rows"] == 20
    assert details["removed_events"] == 0
    assert details["planned_class_counts"] == {"non_failure": 24, "failure": 24}


def test_undersampling_exact_balance_no_duplicates():
    plan, details = sampling_plan(RECORDS, "undersampled", 42, 1)
    assert set(plan) <= set(dict(RECORDS))
    assert all(plan[event] == 1 for event, label in RECORDS if label == 1)
    assert all(multiplicity == 1 for multiplicity in plan.values())
    assert counts(plan) == {0: 4, 1: 4}
    assert details["removed_events"] == 20
    assert details["duplicated_rows"] == 0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_seeded_plan_reproducible_independent_of_input_order(strategy):
    original = sampling_plan(RECORDS, strategy, 42, 1)
    reordered = sampling_plan(reversed(RECORDS), strategy, 42, 1)
    assert original == reordered
    alternative_fold = sampling_plan(RECORDS, strategy, 42, 2)
    assert original[1]["sampling_seed_sha256"] != alternative_fold[1]["sampling_seed_sha256"]


def test_sampling_boundary_excludes_held_fold_and_validation_events():
    allowed = RECORDS[:16] + RECORDS[-3:]
    outside = {event for event, _ in RECORDS} - {event for event, _ in allowed}
    outside |= {"validation-1", "validation-2"}
    for strategy in STRATEGIES:
        plan, _ = sampling_plan(allowed, strategy, 42, 0)
        assert set(plan).isdisjoint(outside)
    assert counts(sampling_plan(allowed, "oversampled", 42, 0)[0], allowed) == {0: 16, 1: 16}


@pytest.mark.parametrize("strategy", ["oversampled", "undersampled"])
def test_resampling_handles_equal_classes_and_reversed_prevalence(strategy):
    balanced = [("a", 0), ("b", 1)]
    assert sampling_plan(balanced, strategy, 42, None)[0] == {"a": 1, "b": 1}
    reverse = [("a", 0), ("b", 1), ("c", 1), ("d", 1)]
    plan, _ = sampling_plan(reverse, strategy, 42, None)
    target = 3 if strategy == "oversampled" else 1
    assert counts(plan, reverse) == {0: target, 1: target}


@pytest.mark.parametrize("invalid", [
    [("a", 1)],
    [("a", 0), ("a", 1)],
    [("a", 2), ("b", 1)],
    [("", 0), ("b", 1)],
])
def test_reject_invalid_fitting_population(invalid):
    with pytest.raises(ValueError):
        sampling_plan(invalid, "oversampled", 42, 0)


def test_reject_unknown_strategy():
    with pytest.raises(ValueError):
        sampling_plan(RECORDS, "smote", 42, 0)


@pytest.mark.parametrize("corruption", [None, "sensor", "membership", "assignments", "csv"])
def test_offline_plans_verify_full_snapshot_provenance(tmp_path, monkeypatch, corruption):
    import csv
    from functools import partial
    import hashlib
    import json

    import deployment.imbalance_experiment as imbalance
    import deployment.parquet_rows as parquet
    from deployment.dataset_provenance import RAW_FIELDS, assignment_digest, verify_snapshot_provenance

    root = tmp_path / "splits"
    root.mkdir()
    raw = tmp_path / "raw.csv"
    partitions = {"train": [], "validation": [], "test": []}
    assignments = []
    with raw.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(RAW_FIELDS))
        writer.writeheader()
        groups = [("train", fold) for fold in range(3)] + [("validation", None), ("test", None)]
        for i, (split, fold) in enumerate(groups):
            for label in (0, 1):
                udi = 2 * i + label + 1
                row = {
                    "event_id": f"kaggle-v4:{udi}", "source_udi": udi,
                    "product_id": f"H{udi}", "label": label, "product_type": "H",
                    "air_temperature_k": 298.1, "process_temperature_k": 308.6,
                    "rotational_speed_rpm": 1500 + udi, "torque_nm": 42.8, "tool_wear_min": udi,
                    "split": split, "fold": fold,
                }
                partitions[split].append(row)
                assignments.append({key: row[key] for key in ("event_id", "label", "split", "fold")})
                writer.writerow({original: row[field] for original, (field, _) in RAW_FIELDS.items()})
    raw_digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    assignments_digest = assignment_digest({
        row["event_id"]: (row["label"], row["split"], row["fold"]) for row in assignments
    })
    verifier = partial(
        verify_snapshot_provenance,
        expected_csv_sha256=raw_digest, expected_assignment_sha256=assignments_digest,
    )
    monkeypatch.setattr(imbalance, "verify_snapshot_provenance", verifier)
    (root / "manifest.json").write_text(json.dumps({
        "num_folds": 3, "splits": {
            "train": {"non_failure": 3, "failure": 3},
            "validation": {"non_failure": 1, "failure": 1},
        },
        "train_folds": {str(i): {"non_failure": 1, "failure": 1} for i in range(3)},
    }))
    opened = []

    def reader(path):
        name = path.name
        opened.append(name)
        assert name != "test"
        return assignments if name == "assignments" else partitions[name]

    monkeypatch.setattr(parquet, "read_local_parquet_rows", reader)
    output = tmp_path / "output"
    if corruption == "sensor":
        partitions["train"][0]["torque_nm"] = 999
    elif corruption == "membership":
        a, b = partitions["train"][0], partitions["validation"][0]
        a["split"], a["fold"] = "validation", None
        b["split"], b["fold"] = "train", 0
        partitions["train"][0], partitions["validation"][0] = b, a
    elif corruption == "assignments":
        # Swap folds of two same-label training events; class and fold counts remain intact.
        assignments[0]["fold"], assignments[2]["fold"] = assignments[2]["fold"], assignments[0]["fold"]
        partitions["train"][0]["fold"], partitions["train"][2]["fold"] = (
            partitions["train"][2]["fold"], partitions["train"][0]["fold"]
        )
    elif corruption == "csv":
        raw.write_bytes(raw.read_bytes() + b"\n")

    if corruption:
        with pytest.raises(ValueError):
            imbalance.audit_split_plans(root, output, 42, raw_path=raw)
        assert not output.exists()
    else:
        report = imbalance.audit_split_plans(root, output, 42, raw_path=raw)
        assert report["snapshot_provenance"]["raw_csv_sha256"] == raw_digest
        assert report["snapshot_provenance"]["assignment_content_sha256"] == assignments_digest
        assert report["snapshot_provenance"]["verified_cohort_rows"] == {"train": 6, "validation": 2}
        assert report["status"] == "sampling_plan_only_no_model_fitted"
        assert len(report["plans"]) == 16
        assert json.loads((output / "sampling_plan.json").read_text()) == report
    assert opened == ["train", "validation", "assignments"]
