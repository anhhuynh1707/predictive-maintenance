from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from deployment.alerts import AlertStore
from deployment import recovery_experiment as recovery
from deployment.recovery_experiment import (
    Publications, publications_between, reconcile_predictions, verify_committed_rows,
)


def reading(event_id, score):
    return {
        "event_id": event_id, "probability": score,
        "event_time": "2027-01-01T00:00:00+00:00",
        "published_at": "2027-01-01T00:00:00+00:00",
    }


def test_restart_sink_fixture_preserves_ack_and_committed_rows(tmp_path: Path):
    # Actual durable SQLite round trip, not a claimed Spark checkpoint restart.
    path = tmp_path / "restart.sqlite"
    checkpoint, source, model, version = "cp", "source", "pipeline", "v1"
    cutoff = 0.65
    store = AlertStore(path)
    store.bind_stream(checkpoint, source, model, version, cutoff)
    store.write_batch(checkpoint, 0, version, cutoff, [reading("a", .65), reading("b", .12)])
    assert store.acknowledge("a", version)
    before = store.predictions()
    ack_time = next(row for row in before if row["event_id"] == "a")["acknowledged_at"]
    # Reopen exactly the same store; verify duplicate batch/event cannot reset ack.
    resumed = AlertStore(path)
    resumed.bind_stream(checkpoint, source, model, version, cutoff)
    resumed.write_batch(checkpoint, 0, version, cutoff, [reading("a", .65)])
    resumed.write_batch(checkpoint, 1, version, cutoff, [reading("a", .65), reading("c", .91)])
    after = resumed.predictions()
    report = reconcile_predictions({"a": .65, "b": .12, "c": .91}, after, version, cutoff,
                                   acknowledged=("a", ack_time))
    assert report["persisted_unique_rows"] == 3
    assert report["alert_count"] == 2
    assert report["acknowledgement_preserved"]
    assert verify_committed_rows(before, after) == 2
    assert resumed.counts() == {"predictions": 3, "alerts": 2, "open_alerts": 1}


def test_reconciliation_rejects_duplicate_missing_score_alert_and_changed_ack(tmp_path):
    store = AlertStore(tmp_path / "fixture.sqlite")
    store.bind_stream("cp", "source", "model", "v1", .65)
    store.write_batch("cp", 0, "v1", .65, [reading("a", .7), reading("b", .1)])
    store.acknowledge("a", "v1")
    rows = store.predictions()
    expected = {"a": .7, "b": .1}
    ack_time = next(r for r in rows if r["event_id"] == "a")["acknowledged_at"]
    with pytest.raises(ValueError, match="Duplicate"):
        reconcile_predictions(expected, rows + [rows[0]], "v1", .65)
    with pytest.raises(ValueError, match="missing"):
        reconcile_predictions(expected, rows[:1], "v1", .65)
    altered = deepcopy(rows)
    altered[0]["probability"] += .01
    with pytest.raises(ValueError, match="score parity"):
        reconcile_predictions(expected, altered, "v1", .65)
    altered = deepcopy(rows)
    next(r for r in altered if r["event_id"] == "a")["alert_status"] = None
    with pytest.raises(ValueError, match="Alert decision"):
        reconcile_predictions(expected, altered, "v1", .65)
    altered = deepcopy(rows)
    next(r for r in altered if r["event_id"] == "a")["acknowledged_at"] = "changed"
    with pytest.raises(ValueError, match="not preserved"):
        reconcile_predictions(expected, altered, "v1", .65, acknowledged=("a", ack_time))
    with pytest.raises(ValueError, match="changed or disappeared"):
        verify_committed_rows(rows, altered)


def test_publication_log_and_strict_outage_interval():
    log = Publications()
    for i in range(4):
        log.record((str(i),), f"2027-01-01T00:00:0{i}+00:00")
    original = log.snapshot()
    log.record(("after",), "2027-01-01T00:00:05+00:00")
    assert len(original) == 4 and log.count() == 5
    assert publications_between(log.snapshot(), "2027-01-01T00:00:01+00:00",
                                "2027-01-01T00:00:03+00:00") == [
        (("2",), "2027-01-01T00:00:02+00:00")
    ]


@pytest.fixture
def historical_inputs(tmp_path, monkeypatch):
    csv = tmp_path / "fixture.csv"
    csv.write_text(
        "UDI,Machine failure,Type,Air temperature [K],Process temperature [K],"
        "Rotational speed [rpm],Torque [Nm],Tool wear [min]\n"
        "1,0,L,298.1,308.1,1550,40.5,1\n"
        "2,1,M,298.2,308.2,1551,40.6,2\n"
        "3,0,H,298.3,308.3,1552,40.7,3\n"
        "4,1,L,298.4,308.4,1553,40.8,4\n"
    )
    monkeypatch.setattr(recovery, "DATASET_SHA256", sha256(csv.read_bytes()).hexdigest())
    monkeypatch.setattr(recovery, "RELEASE_TRAIN_ROWS", 1)
    monkeypatch.setattr(recovery, "RELEASE_VALIDATION_ROWS", 1)
    monkeypatch.setattr(recovery, "RELEASE_HOLDOUT_ROWS", 2)
    raw = recovery.read_verified_raw_rows(csv)
    policy = {
        "model_version": recovery.RELEASE_MODEL, "threshold": recovery.RELEASE_THRESHOLD,
        "candidate_id": recovery.RELEASE_CANDIDATE,
        "development_event_ids": {"train": ["kaggle-v4:1"], "validation": ["kaggle-v4:2"]},
    }
    rows = [
        {"candidate_id": recovery.RELEASE_CANDIDATE, "event_id": "kaggle-v4:3", "label": 0, "probability": .1},
        {"candidate_id": recovery.RELEASE_CANDIDATE, "event_id": "kaggle-v4:4", "label": 1, "probability": .9},
    ]
    monkeypatch.setattr(recovery, "RELEASE_HOLDOUT_SCORE_SHA256", recovery.reference_score_digest(rows))
    return csv, raw, policy, rows


def test_verified_raw_csv_rejects_changed_bytes(historical_inputs):
    csv, raw, _, _ = historical_inputs
    assert raw["kaggle-v4:3"]["rotational_speed_rpm"] == 1552
    csv.write_text(csv.read_text().replace("40.7", "40.8"))
    with pytest.raises(ValueError, match="CSV SHA-256"):
        recovery.read_verified_raw_rows(csv)


def test_reference_provenance_pins_exact_scores_labels_and_policy(historical_inputs):
    _, raw, policy, rows = historical_inputs
    reference = recovery.verify_release_reference(raw, policy, reversed(rows))
    assert reference == {"kaggle-v4:3": .1, "kaggle-v4:4": .9}
    altered = deepcopy(rows)
    altered[0]["probability"] += .0001
    with pytest.raises(ValueError, match="reference digest"):
        recovery.verify_release_reference(raw, policy, altered)
    altered = deepcopy(rows)
    altered[0]["label"] = 1
    with pytest.raises(ValueError, match="reference label"):
        recovery.verify_release_reference(raw, policy, altered)
    altered = deepcopy(policy)
    altered["development_event_ids"]["validation"] = ["kaggle-v4:3"]
    with pytest.raises(ValueError, match="policy complement"):
        recovery.verify_release_reference(raw, altered, rows)
    with pytest.raises(ValueError, match="Duplicate"):
        recovery.verify_release_reference(raw, policy, rows + [rows[0]])


def test_source_provenance_rejects_swapped_ids_and_altered_sensor_values(historical_inputs):
    _, raw, policy, rows = historical_inputs
    reference = recovery.verify_release_reference(raw, policy, rows)
    source = [raw[event] for event in reference]
    assert recovery.verify_source_rows(source, raw, reference) == 2
    altered = deepcopy(source)
    altered[0]["torque_nm"] += .5
    with pytest.raises(ValueError, match="torque_nm differs"):
        recovery.verify_source_rows(altered, raw, reference)
    altered = deepcopy(source)
    altered[0]["label"] = 1
    with pytest.raises(ValueError, match="label differs"):
        recovery.verify_source_rows(altered, raw, reference)
    with pytest.raises(ValueError, match="source IDs differ"):
        recovery.verify_source_rows([raw["kaggle-v4:1"], source[1]], raw, reference)


def test_loaded_model_batch_score_and_alert_equivalence():
    threshold = recovery.RELEASE_THRESHOLD
    reference = {"a": .1, "b": threshold}
    rows = [{"event_id": "a", "probability": .1 + 1e-11}, {"event_id": "b", "probability": threshold}]
    assert recovery.verify_batch_scores(rows, reference, threshold) <= recovery.TOLERANCE
    altered = deepcopy(rows)
    altered[0]["probability"] += .01
    with pytest.raises(ValueError, match="historical score parity"):
        recovery.verify_batch_scores(altered, reference, threshold)
    altered = deepcopy(rows)
    altered[1]["probability"] -= 1e-11
    with pytest.raises(ValueError, match="alert decision parity"):
        recovery.verify_batch_scores(altered, reference, threshold)
    with pytest.raises(ValueError, match="score IDs differ"):
        recovery.verify_batch_scores(rows[:1], reference, threshold)
